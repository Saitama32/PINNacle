from collections import Counter

import pytest
import torch

from RL.rl_algorithms import DQNAgent
from rl_trainer import (
    choose_task_id,
    make_task_scheduler,
    normalize_rl_training_payload,
)


OPTIMIZERS = {
    "Adam": {
        "lr": [1e-3],
        "epochs": [100],
    }
}


def _state(value):
    surface = torch.full((8, 8), float(value))
    return {
        "loss_total": surface.clone(),
        "loss_oper": surface.clone(),
        "loss_bnd": surface.clone(),
        "delta": torch.zeros_like(surface),
    }


def _agent(batch_size=32):
    return DQNAgent(
        n_observation=None,
        n_action=None,
        optimizer_dict=OPTIMIZERS,
        lr=1e-3,
        memory_size=128,
        batch_size=batch_size,
        device="cpu",
        exp=None,
        warmup_updates=0,
        soft_watkins_seq_len=2,
    )


def _fill_buffer(buffer, offset, count=20):
    for index in range(count):
        done = 1 if index % 2 else 0
        reward = 1.0 if done else 0.1
        buffer.push(
            _state(offset + index),
            _state(offset + index + 1),
            (0, {"lr": 0, "epochs": 0}),
            reward,
            done,
            reward,
            0,
        )


def _task_config(task_id, shape=(8, 8)):
    return {
        "task_id": task_id,
        "get_model": lambda: None,
        "train_args": {},
        "AE_model_params": {},
        "AE_train_params": {},
        "loss_surface_params": {
            "x_range": [0.0, 1.0, shape[0] - 1],
            "latent_dim": 2,
        },
        "env_params": {"tolerance": 0.1, "n_save_models": 2},
        "buffer_params": {"proj_name": task_id},
    }


def test_balanced_sampling_uses_exactly_half_from_each_buffer():
    agent = _agent(batch_size=32)
    buffers = {
        "beta40": agent.new_replay_buffer(),
        "beta60": agent.new_replay_buffer(),
    }
    _fill_buffer(buffers["beta40"], offset=40)
    _fill_buffer(buffers["beta60"], offset=60)
    agent.set_replay_buffers(buffers)

    sequences, _, _, _, logical_sequences, task_ids = agent._sample_sequences(
        batch_size=32,
        L=2,
        uniform=True,
        beta=None,
    )

    assert Counter(task_ids) == {"beta40": 16, "beta60": 16}
    assert len(logical_sequences) == 32
    for sequence, task_id in zip(sequences, task_ids):
        first_value = float(sequence[0].state["loss_total"][0, 0])
        if task_id == "beta40":
            assert 40 <= first_value < 60
        else:
            assert 60 <= first_value < 80


def test_online_transition_and_priorities_are_routed_to_source_buffer():
    agent = _agent(batch_size=4)
    buffers = {
        "beta40": agent.new_replay_buffer(),
        "beta60": agent.new_replay_buffer(),
    }
    _fill_buffer(buffers["beta40"], offset=40, count=4)
    _fill_buffer(buffers["beta60"], offset=60, count=4)
    agent.set_replay_buffers(buffers)

    beta40_size = len(buffers["beta40"])
    agent.push_memory((
        _state(100),
        _state(101),
        (0, {"lr": 0, "epochs": 0}),
        1.0,
        1,
        1.0,
        0,
    ), task_id="beta60")
    assert len(buffers["beta40"]) == beta40_size
    assert len(buffers["beta60"]) == 5

    agent._update_sampled_priorities(
        ["beta40", "beta40", "beta60", "beta60"],
        torch.tensor([0, 1, 0, 1]),
        torch.tensor([2.0, 3.0, 5.0, 7.0]),
    )
    assert buffers["beta40"].prior[:2] == pytest.approx([2.0, 3.0])
    assert buffers["beta60"].prior[:2] == pytest.approx([5.0, 7.0])


def test_sampling_rejects_an_empty_task_buffer():
    agent = _agent(batch_size=4)
    buffers = {
        "beta40": agent.new_replay_buffer(),
        "beta60": agent.new_replay_buffer(),
    }
    _fill_buffer(buffers["beta40"], offset=40, count=4)
    agent.set_replay_buffers(buffers)

    assert not agent.replay_ready()
    with pytest.raises(RuntimeError, match="beta60.*empty"):
        agent._sample_sequences(batch_size=4, L=2, uniform=True)


def test_balanced_multi_buffer_optimizer_step_runs_end_to_end():
    agent = _agent(batch_size=4)
    buffers = {
        "beta40": agent.new_replay_buffer(),
        "beta60": agent.new_replay_buffer(),
    }
    _fill_buffer(buffers["beta40"], offset=40, count=8)
    _fill_buffer(buffers["beta60"], offset=60, count=8)
    agent.set_replay_buffers(buffers)

    optimizer_losses, parameter_losses = agent.optim_(iters=1)

    assert len(optimizer_losses) == 1
    assert len(parameter_losses) == 1
    assert torch.isfinite(torch.tensor(optimizer_losses)).all()
    assert torch.isfinite(torch.tensor(parameter_losses)).all()


def test_payload_v2_and_legacy_payload_are_normalized():
    tasks = [_task_config("beta40"), _task_config("beta60")]
    optimizers, normalized = normalize_rl_training_payload(
        {"version": 2, "optimizers": OPTIMIZERS, "tasks": tasks},
        {},
    )
    assert optimizers == OPTIMIZERS
    assert [task["task_id"] for task in normalized] == ["beta40", "beta60"]

    legacy_surface = {"x_range": [0.0, 1.0, 7], "latent_dim": 2}
    legacy = (
        lambda: None,
        {},
        OPTIMIZERS,
        {},
        {},
        legacy_surface,
    )
    _, normalized_legacy = normalize_rl_training_payload(
        legacy,
        {
            "tolerance": 0.1,
            "n_save_models": 2,
            "proj_name": "legacy-project",
        },
    )
    assert normalized_legacy[0]["task_id"] == "default"
    assert normalized_legacy[0]["buffer_params"]["proj_name"] == "legacy-project"


def test_payload_rejects_duplicate_tasks_and_mismatched_state_shapes():
    duplicate_tasks = [_task_config("same"), _task_config("same")]
    with pytest.raises(ValueError, match="Duplicate task_id"):
        normalize_rl_training_payload(
            {"version": 2, "optimizers": OPTIMIZERS, "tasks": duplicate_tasks},
            {},
        )

    mismatched_tasks = [
        _task_config("beta40", shape=(8, 8)),
        _task_config("beta60", shape=(10, 10)),
    ]
    with pytest.raises(ValueError, match="same spatial shape"):
        normalize_rl_training_payload(
            {"version": 2, "optimizers": OPTIMIZERS, "tasks": mismatched_tasks},
            {},
        )


def test_task_scheduler_is_reproducible_and_isolated():
    task_ids = ["beta40", "beta60"]
    first_rng = make_task_scheduler(1234)
    second_rng = make_task_scheduler(1234)
    first = [choose_task_id(task_ids, first_rng) for _ in range(100)]
    second = [choose_task_id(task_ids, second_rng) for _ in range(100)]

    assert first == second
    assert set(first) == set(task_ids)
