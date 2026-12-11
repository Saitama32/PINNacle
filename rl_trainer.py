import os
import sys
import time
import json
import dill
import random
import itertools
import copy
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, List
import datetime

dill.settings["recurse"] = True
import torch
import deepxde as dde
from RL.rl_environment import EnvRLOptimizer
from RL.rl_algorithms import DQNAgent
from src.utils.callbacks import ModelSaverCallback  
from deepxde.optimizers.config import set_LBFGS_options, set_MUON_options, set_PSO_options, LBFGS_options, PSO_options
from deepxde.optimizers.pytorch.optimizers import get as get_pytorch_optimizer
from deepxde.optimizers.pytorch.pcgrad import PCGrad
from deepxde.optimizers.pytorch.soap import SOAP
from deepxde.optimizers.pytorch.ssbroyden import SSBroyden
from typing import Any, Dict
from RL.rl_utils.load_buffer.load_exps_from_comet import collect_all_comet_transitions

# Enforce single-precision defaults before any model/layer creation.
dde.config.set_default_float("float32")
torch.set_default_dtype(torch.float32)


device = 'cuda' if torch.cuda.is_available() else 'cpu'

output_dir = os.path.join('.', 'transitions')

os.makedirs(output_dir, exist_ok=True)


@dataclass
class RLTaskRuntime:
    task_id: str
    get_model: Any
    model: Any
    loss_weights: Any
    train_args: Dict[str, Any]
    env: Any
    zero_state: Any
    AE_model_params: Dict[str, Any]
    AE_train_params: Dict[str, Any]
    loss_surface_params: Dict[str, Any]
    env_params: Dict[str, Any]
    buffer_params: Dict[str, Any]


_LEGACY_BUFFER_PARAM_KEYS = (
    "max_exps_last",
    "prev_tol",
    "use_tol",
    "new_tol",
    "log_key",
    "proj_name",
    "reset_success_done_to_failure",
    "recompute_chain_rewards",
    "set_reward_from_next_loss",
    "recover_current_loss_from_solver_models",
    "dde_pde_model",
)


def normalize_rl_training_payload(payload, rl_agent_params):
    """Normalize legacy tuple payloads and the versioned multi-task payload."""
    if isinstance(payload, dict):
        version = payload.get("version")
        if version != 2:
            raise ValueError(f"Unsupported RL payload version: {version!r}")
        optimizers = payload.get("optimizers")
        tasks = payload.get("tasks")
        if not isinstance(optimizers, dict) or not optimizers:
            raise ValueError("RL payload v2 requires a non-empty 'optimizers' dict")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("RL payload v2 requires a non-empty 'tasks' list")
        tasks = [copy.copy(task) for task in tasks]
    else:
        if not isinstance(payload, (tuple, list)) or len(payload) != 6:
            raise ValueError(
                "RL payload must be a legacy 6-item tuple or a version=2 dict"
            )
        (
            get_model,
            train_args,
            optimizers,
            AE_model_params,
            AE_train_params,
            loss_surface_params,
        ) = payload
        buffer_params = {
            key: rl_agent_params[key]
            for key in _LEGACY_BUFFER_PARAM_KEYS
            if key in rl_agent_params
        }
        tasks = [{
            "task_id": "default",
            "get_model": get_model,
            "train_args": train_args,
            "AE_model_params": AE_model_params,
            "AE_train_params": AE_train_params,
            "loss_surface_params": loss_surface_params,
            "env_params": {
                "tolerance": rl_agent_params["tolerance"],
                "n_save_models": rl_agent_params["n_save_models"],
            },
            "buffer_params": buffer_params,
        }]

    required_task_keys = (
        "task_id",
        "get_model",
        "train_args",
        "AE_model_params",
        "AE_train_params",
        "loss_surface_params",
        "env_params",
        "buffer_params",
    )
    task_ids = []
    state_shapes = []
    for task in tasks:
        missing = [key for key in required_task_keys if key not in task]
        if missing:
            raise ValueError(
                f"Task config is missing required keys: {', '.join(missing)}"
            )
        task_id = task["task_id"]
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Every task_id must be a non-empty string")
        if task_id in task_ids:
            raise ValueError(f"Duplicate task_id: {task_id!r}")
        task_ids.append(task_id)
        state_shapes.append(tuple(get_state_shape(task["loss_surface_params"])))

    if len(set(state_shapes)) != 1:
        shape_by_task = dict(zip(task_ids, state_shapes))
        raise ValueError(
            "All multi-task states must have the same spatial shape; got "
            f"{shape_by_task}"
        )
    return optimizers, tasks


def make_task_scheduler(seed):
    """Build an RNG isolated from replay and epsilon-greedy randomness."""
    if isinstance(seed, str) and seed.strip().lower() == "random":
        return random.Random()
    return random.Random(int(seed))


def choose_task_id(task_ids, scheduler_rng):
    if not task_ids:
        raise ValueError("Cannot choose from an empty task list")
    return scheduler_rng.choice(list(task_ids))

# --- утилита: реинициализация torch модулей (для "новой траектории") ---
def reinit_torch_weights(module):
    import torch

    if isinstance(module, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)

def get_state_shape(loss_surface_params):
    if loss_surface_params.get("state_type") == "raw_loss":
        return (int(loss_surface_params.get("raw_loss_state_len", 10)),)

    min_x, max_x, xnum = loss_surface_params["x_range"]
    step_size = (max_x - min_x) / xnum
    latent_dim = int(loss_surface_params.get("latent_dim", 2))
    if latent_dim < 1:
        raise ValueError(f"latent_dim must be at least 1, got {latent_dim}.")

    coords = torch.arange(min_x, max_x + step_size, step_size)

    return (len(coords),) * latent_dim


def _serialize_solver_models(solver_models):
    if solver_models is None:
        return None

    serialized_models = []
    for solver_model in solver_models:
        if solver_model is None:
            serialized_models.append(None)
            continue
        serialized_models.append({
            "class_name": type(solver_model).__name__,
            "state_dict": {
                key: value.detach().to("cpu").clone()
                for key, value in solver_model.state_dict().items()
            },
        })
    return serialized_models


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _seed_policy_evaluation(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_torch_optimizer(opt_name: str, params, action: Dict[str, Any], model=None):

    name = (opt_name or "").lower()
    opt_params = action.get("params", {})
    if name == "adam":
        lr = float(opt_params.get("lr", 1e-3))
        return torch.optim.Adam(
            params, lr=lr,
        )

    if name == "soap":
        lr = float(opt_params.get("lr", 3e-4))
        return SOAP(
            params,
            lr=lr,
        )

    if name == "muon":
        lr = float(opt_params.get("lr", 2e-2))
        set_MUON_options(
            momentum=float(opt_params.get("momentum", 0.95)),
            ns_steps=int(opt_params.get("ns_steps", 5)),
            adam_lr=float(opt_params.get("adam_lr", 3e-4)),
        )
        opt, _ = get_pytorch_optimizer(
            params,
            "muon",
            learning_rate=lr,
            model=model,
        )
        return opt

    if name == "pcgrad":
        lr = float(opt_params.get("lr", 1e-3))
        return PCGrad(
            torch.optim.Adam(params, lr=lr),
        )

    if name in ["ssbroyden", "ss-broyden", "ss_broyden"]:
        lr = float(opt_params.get("lr", 1.0))
        tolerance_grad = float(opt_params.get("tolerance_grad", 1e-10))
        debug = bool(opt_params.get("debug", False))
        debug_every = int(opt_params.get("debug_every", 100))
        return SSBroyden(
            params,
            lr=lr,
            tolerance_grad=tolerance_grad,
            debug=debug,
            debug_every=debug_every,
        )

    if name in ["lbfgs", "l-bfgs", "l_bfgs", "LBFGS"]:
        # torch LBFGS (для pytorch backend DeepXDE норм)
        opt = torch.optim.LBFGS(
            params,
            lr=action["params"]["lr"],
            line_search_fn="strong_wolfe",
            max_iter = 10
        )

        return opt 

    if name in ["pso", "PSO", "Pso"]:
        # Передаём гиперпараметры через глобальные PSO_options
        set_PSO_options(
            lr=float(opt_params.get("lr", 1e-3)),
        )
        return "PSO"  # deepxde/optimizers/pytorch/pso.PSO

    raise ValueError(f"Unknown optimizer type: {opt_name}. Expected Adam / SOAP / Muon / PCGrad / SSBroyden / LBFGS / PSO.")


def _extract_weighted_train_loss(model) -> float:
    loss_train = getattr(getattr(model, "train_state", None), "loss_train", None)
    if loss_train is None:
        return float("nan")

    loss_train = np.asarray(loss_train, dtype=np.float64)
    loss_value = float(np.sum(loss_train))
    if not np.isfinite(loss_value) or loss_value < 0.0:
        return float("nan")
    return loss_value


def _log_replay_action_diagnostics(agent, replay_buffer=None, task_id=None):
    replay_buffer = replay_buffer or agent.replay_buffer
    action_stats = {
        action_idx: {
            "count": 0,
            "reward_sum": 0.0,
            "success_nonterminal_count": 0,
            "success_terminal_count": 0,
        }
        for action_idx in agent.i2opt
    }

    current_chain = []

    def action_idx_of(transition):
        action = transition.action
        return int(action[0])

    def record_success_chain(chain):
        if not chain or int(chain[-1].done) != 1:
            return
        for transition in chain[:-1]:
            action_stats[action_idx_of(transition)]["success_nonterminal_count"] += 1
        action_stats[action_idx_of(chain[-1])]["success_terminal_count"] += 1

    for transition in replay_buffer.memory:
        action_idx = action_idx_of(transition)
        stats = action_stats[action_idx]
        stats["count"] += 1
        stats["reward_sum"] += float(transition.reward)

        current_chain.append(transition)
        if int(transition.done) != 0:
            record_success_chain(current_chain)
            current_chain = []

    task_suffix = f" for task={task_id!r}" if task_id is not None else ""
    print(f"\nPost-processed replay diagnostics{task_suffix}:")
    for action_idx, optim_name in agent.i2opt.items():
        stats = action_stats[action_idx]
        count = stats["count"]
        reward_mean = stats["reward_sum"] / max(count, 1)
        print(
            f"  {action_idx} -> {optim_name}: count={count}, "
            f"reward_mean={reward_mean:.6f}, "
            f"success_nonterminal={stats['success_nonterminal_count']}, "
            f"success_terminal={stats['success_terminal_count']}"
        )


def _print_offline_greedy_chain_diagnostic(
    agent, replay_buffer=None, task_id=None, max_states=16
):
    replay_buffer = replay_buffer or agent.replay_buffer
    success_indexes = set(replay_buffer.success_indexes)
    successful_chains = []
    current_chain = []

    for index, transition in enumerate(replay_buffer.memory):
        current_chain.append((index, transition))
        if int(transition.done) != 0:
            if index in success_indexes:
                successful_chains.append(current_chain)
            current_chain = []

    if not successful_chains:
        task_suffix = f" task={task_id!r}" if task_id is not None else ""
        print(
            "\nOffline greedy-chain diagnostic: no successful chain found."
            f"{task_suffix}"
        )
        return

    successful_chains.sort(key=lambda chain: (len(chain), chain[0][0]))
    chain = successful_chains[len(successful_chains) // 2]

    state_rows = [
        (position, transition.state, int(transition.action[0]))
        for position, (_, transition) in enumerate(chain)
    ]

    if len(state_rows) > max_states:
        selected = np.linspace(
            0, len(state_rows) - 1, num=max_states, dtype=int
        )
        state_rows = [state_rows[index] for index in np.unique(selected)]

    state_batch = torch.stack(
        [agent._stack_state(state) for _, state, _ in state_rows],
        dim=0,
    )

    with agent._evaluation_mode(agent.model_optim), torch.no_grad():
        _, q_values = agent.model_optim(state_batch)

    q_values = q_values.detach().cpu()
    greedy_actions = q_values.argmax(dim=1)
    top_values = torch.topk(q_values, k=min(2, q_values.shape[1]), dim=1).values

    action_counts = {action_idx: 0 for action_idx in agent.i2opt}
    print(
        "\nOffline greedy-chain diagnostic: "
        f"task={task_id!r}, chain_len={len(chain)}, "
        f"evaluated_states={len(state_rows)}"
    )
    print("  pos | replay_action | greedy_action | q_gap | q_values")
    for row_index, (position, _, replay_action) in enumerate(state_rows):
        greedy_action = int(greedy_actions[row_index])
        action_counts[greedy_action] += 1
        q_gap = (
            float(top_values[row_index, 0] - top_values[row_index, 1])
            if top_values.shape[1] > 1
            else float("nan")
        )
        replay_name = agent.i2opt[replay_action]
        q_text = ", ".join(
            f"{agent.i2opt[action_idx]}={float(q_values[row_index, action_idx]):.3f}"
            for action_idx in agent.i2opt
        )
        print(
            f"  {position:>3} | {replay_name:<15} | "
            f"{agent.i2opt[greedy_action]:<13} | {q_gap:>5.3f} | {q_text}"
        )

    selected_counts = {
        agent.i2opt[action_idx]: count
        for action_idx, count in action_counts.items()
        if count > 0
    }
    print(
        "  greedy_counts="
        f"{selected_counts}, unique_actions={len(selected_counts)}, "
        f"single_action_collapse={len(selected_counts) == 1}"
    )


def _evaluate_greedy_policy(
    *, model_factory, rl_agent, optimizers_dict, equation_params,
    AE_model_params, AE_train_params, loss_surface_params, n_save_models,
    tolerance, zero_state, display_every, save_path, checkpoint_step, config,
):
    """Run isolated greedy rollouts and return aggregate policy metrics."""
    n_trajectories = int(config.get("n_trajectories", 4))
    max_actions = int(config.get("max_actions_per_trajectory", 12))
    seed = int(config.get("seed", 1729))
    if n_trajectories <= 0 or max_actions <= 0:
        raise ValueError(
            "policy_evaluation requires positive n_trajectories and "
            "max_actions_per_trajectory"
        )
    rng_state = _capture_rng_state()
    successes, best_losses, final_losses, lengths = [], [], [], []
    eval_dir = os.path.join(save_path, "policy_evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    try:
        for trajectory_i in range(n_trajectories):
            # Common random numbers: every checkpoint sees the same starts.
            _seed_policy_evaluation(seed + trajectory_i)
            eval_model, eval_loss_weights = model_factory()
            eval_env = EnvRLOptimizer(
                optimizers=optimizers_dict,
                equation_params=equation_params,
                callbacks=None,
                AE_model_params=copy.deepcopy(AE_model_params),
                AE_train_params=copy.deepcopy(AE_train_params),
                loss_surface_params=copy.deepcopy(loss_surface_params),
                n_save_models=n_save_models,
                tolerance=tolerance,
            )
            state = zero_state()
            last_opt = None
            same_opt_streak = 0
            losses = []
            done = 0

            for action_i in range(max_actions):
                action, _ = rl_agent.select_greedy_action(state)
                if last_opt == action["type"]:
                    same_opt_streak += 1
                else:
                    same_opt_streak = 0
                last_opt = action["type"]

                chunk_iters = int(action["epochs"])
                torch_opt = _build_torch_optimizer(
                    action["type"], eval_model.net.parameters(), action,
                    model=eval_model.net,
                )
                eval_model.compile(torch_opt, loss_weights=eval_loss_weights)
                eval_model.optimizer = torch_opt
                saver = ModelSaverCallback(
                    total_iterations=chunk_iters,
                    n_save_models=n_save_models,
                )
                eval_model.train(
                    iterations=chunk_iters,
                    display_every=display_every,
                    callbacks=[saver],
                    model_save_path=eval_dir,
                    save_model=False,
                )

                train_loss = _extract_weighted_train_loss(eval_model)
                if not np.isfinite(train_loss):
                    done = -1
                    break

                losses.append(float(train_loss))
                eval_env.solver_models = saver.saved_models
                eval_env.reward_params = {"loss": train_loss}
                # This is equivalent to the legacy t == 10 penalty: action 12
                # observes the failure flag if action 11 did not succeed.
                eval_env.rl_penalty = -1 if action_i == max_actions - 1 else 0
                eval_env.set_step_context(
                    prev_state=state,
                    step_i=action_i,
                    same_opt_streak=same_opt_streak,
                    is_model=True,
                    rl_opt_step=rl_agent.opt_step,
                    prev_reward_scalar=None,
                )
                state, _, done, _ = eval_env.step()
                if done != 0:
                    break

            successes.append(float(done == 1))
            best_losses.append(min(losses) if losses else float("inf"))
            final_losses.append(losses[-1] if losses else float("inf"))
            lengths.append(len(losses))
    finally:
        _restore_rng_state(rng_state)

    metrics = {
        "eval_policy/success_rate": float(np.mean(successes)),
        "eval_policy/best_loss_median": float(np.median(best_losses)),
        "eval_policy/final_loss_median": float(np.median(final_losses)),
        "eval_policy/actions_mean": float(np.mean(lengths)),
    }
    print(
        "\nGreedy policy evaluation "
        f"at {checkpoint_step} online actions: {metrics}\n"
    )
    return metrics


def run_deepxde_rl_training(
    model,
    loss_weights,
    train_args: Dict[str, Any],
    rl_agent_params,
    optimizers_dict: Dict[str, Any],
    AE_model_params=None,
    AE_train_params=None,
    loss_surface_params=None,
    save_path: str = ".",
    model_factory=None,

):
    """
    model: deepxde.Model (уже созданный get_model())
    train_args: то, что раньше шло в model.train(**train_args)
    env_ctor: класс/фабрика EnvRLOptimizer
    agent_ctor: класс/фабрика DQNAgent
    """

    # callbacks базовые (Tester/Loss/Plot и т.п.)
    base_callbacks = train_args.get("callbacks", [])
    equation_params = train_args.get("equation_params", [])
    display_every = int(train_args.get("display_every", 100))

    # создаём env/agent (как раньше внутри model.py, только теперь снаружи)
    env = EnvRLOptimizer(optimizers=optimizers_dict,
                         equation_params=equation_params,
                         callbacks=None,
                         AE_model_params=AE_model_params,
                         AE_train_params=AE_train_params,
                         loss_surface_params=loss_surface_params,
                         n_save_models=rl_agent_params['n_save_models'],
                         tolerance=rl_agent_params["tolerance"])
    env.configure_chain_reward(
        alpha=rl_agent_params.get("chain_reward_alpha", 0.2),
        dense_clip=rl_agent_params.get("chain_reward_dense_clip", 5.0),
        success_bonus=rl_agent_params.get("chain_success_bonus", 10.0),
        fail_penalty=rl_agent_params.get("chain_fail_penalty", -5.0),
    )

    # These objects must be created after the first optimizer is started
    n_observation = env.observation_space
    # state_dim = np.prod(env.observation_space.shape)
    n_action = env.action_space

    rl_agent = DQNAgent(n_observation,
                        n_action,
                        optimizer_dict=optimizers_dict,
                        memory_size=rl_agent_params["rl_buffer_size"],
                        gamma=rl_agent_params["gamma"],
                        lr=rl_agent_params["lr"],
                        device=device,
                        batch_size=rl_agent_params["rl_batch_size"],
                        n_transitions_reinit = rl_agent_params["n_transitions_reinit"],
                        include_terminal_starts=rl_agent_params.get(
                            "include_terminal_starts", False
                        ),
                        use_prioritized_replay=rl_agent_params.get(
                            "use_prioritized_replay", True
                        ),
                        use_soft_watkins=rl_agent_params.get(
                            "use_soft_watkins", True
                        ),
                        use_trust_region_masking=rl_agent_params.get(
                            "use_trust_region_masking", True
                        ),
                        train_all_suffixes=rl_agent_params.get(
                            "train_all_suffixes", False
                        ),
                        network_normalization=rl_agent_params.get(
                            "network_normalization", "batchnorm"
                        ),
                        group_norm_groups=rl_agent_params.get(
                            "group_norm_groups", 8
                        ),
                        soft_watkins_lambda=rl_agent_params.get(
                            "soft_watkins_lambda", 0.95
                        ),
                        soft_watkins_kappa=rl_agent_params.get(
                            "soft_watkins_kappa", 0.7
                        ),
                        soft_watkins_seq_len=rl_agent_params.get(
                            "soft_watkins_seq_len", 12
                        ),
                        exp = rl_agent_params["exp"],
                        model_snapshot_dir=f"{save_path}/rl_model_snapshots")

    # init state (как у тебя в model.py: нулевые карты)
    state_shape = get_state_shape(loss_surface_params)
    def zero_state():
        z = torch.zeros(state_shape, device=device)
        return {"loss_total": z.clone(), "loss_oper": z.clone(), "loss_bnd": z.clone()}
    
    rl_agent.replay_buffer = collect_all_comet_transitions(rl_agent.replay_buffer, max_exps_last=rl_agent_params.get("max_exps_last", 200), tolerance = rl_agent_params["tolerance"],
                                                           prev_tol= rl_agent_params["prev_tol"], use_tol = rl_agent_params["use_tol"], new_tol = rl_agent_params["new_tol"],
                                                           use_log_state=rl_agent_params["log_key"], 
                                                           proj_name=rl_agent_params["proj_name"],
                                                           reset_success_done_to_failure=rl_agent_params.get("reset_success_done_to_failure", False),
                                                           recompute_chain_rewards=rl_agent_params.get("recompute_chain_rewards", False),
                                                           set_reward_from_next_loss=rl_agent_params.get("set_reward_from_next_loss", False),
                                                           recover_current_loss_from_solver_models=rl_agent_params.get("recover_current_loss_from_solver_models", False),
                                                           dde_pde_model=rl_agent_params.get("dde_pde_model", loss_surface_params.get("dde_pde_model")))
    _log_replay_action_diagnostics(rl_agent)

    offline_pretrain_steps = int(rl_agent_params.get("offline_pretrain_steps", 0))
    offline_pretrain_iters = int(rl_agent_params.get("offline_pretrain_iters", 5))
    if offline_pretrain_steps > 0:
        if len(rl_agent.replay_buffer) < rl_agent.batch_size:
            raise RuntimeError(
                "Not enough replay transitions for offline pretraining: "
                f"{len(rl_agent.replay_buffer)} < batch_size({rl_agent.batch_size})"
            )

        print(
            "\nStarting offline RL pretraining: "
            f"steps={offline_pretrain_steps}, iters_per_step={offline_pretrain_iters}."
        )
        for step in range(1, offline_pretrain_steps + 1):
            loss_optim, loss_param = rl_agent.optim_(iters=offline_pretrain_iters)
            rl_agent.steps_done += 1
            if not loss_optim or not loss_param:
                raise RuntimeError(
                    f"Offline pretraining stopped at step {step}: no updates were made."
                )
            print(
                f"[offline {step}/{offline_pretrain_steps}] "
                f"optim_loss_mean={np.mean(loss_optim):.6f}, "
                f"param_loss_mean={np.mean(loss_param):.6f}"
            )

        _print_offline_greedy_chain_diagnostic(rl_agent)
        rl_agent.reinit_target()
        rl_agent.transition_counter = 0

    rl_agent.start_epsilon_schedule()
    print(
        "Epsilon schedule starts at global metric step "
        f"{rl_agent.epsilon_step_offset}; first online interaction uses step 0."
    )
    policy_eval_config = rl_agent_params.get("policy_evaluation", {})
    policy_eval_enabled = bool(policy_eval_config.get("enabled", False))
    policy_eval_every = int(policy_eval_config.get("every_actions", 100))
    if policy_eval_enabled and model_factory is None:
        raise ValueError("policy_evaluation requires model_factory")
    if policy_eval_enabled and policy_eval_every <= 0:
        raise ValueError("policy_evaluation.every_actions must be positive")
    next_policy_eval_step = policy_eval_every
    # if backup_params is not None:
    #     optim_state, params_state = load_rl_agent_from_comet(backup_params["experiment_key"], map_location=device_type())
    #     rl_agent.model_optim.load_state_dict(optim_state)
    #     rl_agent.model_params.load_state_dict(params_state)

    idx_traj = 0

    for traj in range(train_args["n_trajectories"]):
        # реинициализация сети на новую траекторию
        if hasattr(model.net, "apply"):
            model.net.apply(reinit_torch_weights)

        # сброс локальных переменных траектории
        state = zero_state()
        prev_reward = -1.0
        last_opt = None
        same_opt_streak = 0
        optimizers_history = []
        rl_penalty = 0
        total_reward = 0.0
        trajectory_transitions = []
        trajectory_losses = []
        final_done = 0

        print('\n############################################################################' +
        f'\nStarting trajectory {idx_traj + 1}/{rl_agent_params["n_trajectories"]} ' +
        'with a new initial point.')


        for t in itertools.count():

            # --- agent action ---
            action, action_raw, is_model = rl_agent.select_action(state)
            agent_step = rl_agent.steps_done
            action_raw[2]['epochs'] = action_raw[1]
            action_raw = (action_raw[0], action_raw[2])

            # штраф за повтор оптимизатора (как у тебя было)
            if last_opt == action["type"]:
                same_opt_streak += 1
            else:
                same_opt_streak = 0
            last_opt = action["type"]

            if is_model:
                print("Action by model")
            else:
                print("Action by epsilon-greedy")
            print(f"\naction = {action}")

            # --- compile optimizer for this chunk ---
            chunk_iters = int(action["epochs"])
            torch_opt = _build_torch_optimizer(action["type"], model.net.parameters(), action, model=model.net)


            model.compile(torch_opt, loss_weights=loss_weights)
            model.optimizer = torch_opt
            saver = ModelSaverCallback(total_iterations=chunk_iters, n_save_models=train_args['n_save_models'])
            callbacks = list(base_callbacks) + [saver]

            print('\n===========================================================================\n' +
                    f'\nRL agent training: step {t + 1}.'
                    f'\nTime: {datetime.datetime.now()}.'
                    f'\nUsing optimizer: {action["type"]} for {action["epochs"]} epochs.'
                    f'\nTotal Reward = {total_reward}.\n')

            model.train(
                iterations=chunk_iters,
                display_every=display_every,
                callbacks=callbacks,
                model_save_path=save_path,
                save_model=False,
            )

            solver_models = saver.saved_models
            tester_callback = callbacks[0]
            rmse = tester_callback.rmse
            b_rmse = tester_callback.brmse
            train_loss = _extract_weighted_train_loss(model)
            transition_ready = False

            if np.isfinite(train_loss):
                print(f"Operator RMSE: {rmse}, Boundary RMSE: {b_rmse}")
                print(f"Weighted train loss: {train_loss}")
                old_raw_reward = float(
                    (rmse if np.isfinite(rmse) else 0.0)
                    + (b_rmse if np.isfinite(b_rmse) else 0.0)
                )

                env.solver_models = solver_models
                env.reward_params = {
                    "loss": train_loss,
                }
                env.rl_penalty = rl_penalty

                optimizers_history.append(action["type"])
                print(f'\nPassed optimizer {action["type"]}.')


                env.set_step_context(
                    prev_state=state,
                    step_i=t,
                    same_opt_streak=same_opt_streak,
                    is_model=is_model,
                    rl_opt_step=rl_agent.opt_step,
                    prev_reward_scalar=None if prev_reward == -1 else prev_reward,
                )

                next_state, reward_shaped, done, info = env.step()
                final_done = done
                transition_ready = True

                # prev_reward — теперь просто хранит reward_scalar из info
                prev_reward = info["reward_scalar"]

                trajectory_transitions.append({
                    "state": state,
                    "next_state": next_state,
                    "solver_models": _serialize_solver_models(solver_models),
                    "action_raw": action_raw,
                    "agent_step": agent_step,
                    "done": done,
                    "opt_model_i": info["opt_model_i"],
                    "reward_scalar": float(info["reward_scalar"]),
                    "old_reward_model": float(reward_shaped.item()),
                    "old_raw_reward": old_raw_reward,
                    "current_loss": float(train_loss),
                })
                trajectory_losses.append(float(train_loss))

                total_reward += float(reward_shaped.item())
            else:
                done = -1
                final_done = -1
                reward_shaped = torch.tensor(-10.0, device=device)
                info = {
                    "reward_scalar": 0.0,
                    "opt_model_i": -1,
                }
                print(f"Operator RMSE: {rmse}, Boundary RMSE: {b_rmse}. Stopping trajectory with done = -1.")
                print(f"Weighted train loss: {train_loss}. Stopping trajectory with done = -1.")

            print(f'\nCurrent reward after {action["type"]} optimizer: {info["reward_scalar"]}.\n'
                    f'Reward after taking prev reward and penalty: {reward_shaped}\n'
                    f'Total reward after using {", ".join(optimizers_history)} '
                    f'{"optimizers" if len(optimizers_history) > 1 else "optimizer"}: {total_reward}.\n'
                    f'\ndone = {done}')
            
            if len(rl_agent.replay_buffer) >= rl_agent_params["agent_min_buffer"]:
                rl_agent.optim_(iters=rl_agent_params["agent_update_iters"])

            # callbacks.callbacks[1].save_every = self.t
            # env.render()
            if transition_ready:
                state = next_state
            if done == 1:
                break
            elif done == 0:
                if t == 10:
                    rl_penalty = -1 
            elif done == -1:
                rl_penalty = 0
                break

        if len(trajectory_transitions) > 0:
            if final_done == -1:
                trajectory_transitions[-1]["done"] = -1

            trajectory_rewards = env.compute_chain_rewards(
                losses=trajectory_losses,
                done=final_done,
            )

            assert len(trajectory_rewards) == len(trajectory_transitions), (
                f"len(trajectory_rewards)={len(trajectory_rewards)} != "
                f"len(trajectory_transitions)={len(trajectory_transitions)}"
            )

            chain_total_reward = 0.0

            for tr, chain_reward in zip(trajectory_transitions, trajectory_rewards):
                chain_reward = float(chain_reward)
                chain_total_reward += chain_reward

                rl_agent.push_memory((
                    tr["state"],
                    tr["next_state"],
                    tr["action_raw"],
                    chain_reward,
                    tr["done"],
                    chain_reward,
                    tr["opt_model_i"],
                ))

                step_done = tr["agent_step"]

                try:
                    file_path = os.path.join(output_dir, f'transitions_{step_done}.pt')

                    entry = {
                        'state': tr["state"],
                        'next_state': tr["next_state"],
                        'solver_models': tr["solver_models"],
                        'action': tr["action_raw"],
                        'reward': tr["reward_scalar"],
                        'current_loss': tr["current_loss"],
                        'done': tr["done"],
                        'reward_model_raw': chain_reward,
                        'reward_model': chain_reward,
                        'reward_scheme': "env_chain_reward",
                        'old_reward_model': tr["old_reward_model"],
                        'old_raw_reward': tr["old_raw_reward"],
                        'opt_model_i': tr["opt_model_i"],
                    }
                    torch.save(entry, file_path)

                    rl_agent_params['exp'].log_asset(
                        file_path,
                        file_name=f"entry_step_{step_done}.pt",
                        step=step_done,
                        overwrite=True
                    )

                except Exception as e:
                    print(e)

            print(
                f"\nPushed trajectory with env chain rewards. "
                f"steps={len(trajectory_transitions)}, "
                f"final_loss={trajectory_losses[-1]}, "
                f"final_done={final_done}, "
                f"chain_total_reward={chain_total_reward}\n"
            )

            if len(rl_agent.replay_buffer) >= rl_agent_params["agent_min_buffer"]:
                rl_agent.optim_(iters=rl_agent_params["agent_update_iters"])


        if done == 1:
            idx_traj += 1

        online_steps = rl_agent.steps_done - rl_agent.epsilon_step_offset
        while policy_eval_enabled and online_steps >= next_policy_eval_step:
            eval_metrics = _evaluate_greedy_policy(
                model_factory=model_factory,
                rl_agent=rl_agent,
                optimizers_dict=optimizers_dict,
                equation_params=equation_params,
                AE_model_params=AE_model_params,
                AE_train_params=AE_train_params,
                loss_surface_params=loss_surface_params,
                n_save_models=rl_agent_params['n_save_models'],
                tolerance=rl_agent_params["tolerance"],
                zero_state=zero_state,
                display_every=display_every,
                save_path=save_path,
                checkpoint_step=next_policy_eval_step,
                config=policy_eval_config,
            )
            rl_agent_params["exp"].log_metrics(
                eval_metrics,
                step=next_policy_eval_step,
            )
            next_policy_eval_step += policy_eval_every


def _replay_preflight_summary(task_id, replay_buffer):
    terminal_count = sum(
        int(int(transition.done) != 0) for transition in replay_buffer.memory
    )
    success_count = len(replay_buffer.success_indexes)
    print(
        f"Replay preflight: task={task_id!r}, transitions={len(replay_buffer)}, "
        f"terminal_chains={terminal_count}, successful_chains={success_count}"
    )
    return {
        "transitions": len(replay_buffer),
        "terminal_chains": terminal_count,
        "successful_chains": success_count,
    }


def _build_task_runtimes(task_configs, rl_agent_params, optimizers_dict, device):
    runtimes = []
    for task in task_configs:
        task_id = task["task_id"]
        get_model = task["get_model"]
        train_args = task["train_args"]
        env_params = dict(task["env_params"])
        buffer_params = dict(task["buffer_params"])
        loss_surface_params = task["loss_surface_params"]
        AE_model_params = task["AE_model_params"]
        AE_train_params = task["AE_train_params"]

        model, loss_weights = get_model()
        n_save_models = int(
            env_params.get(
                "n_save_models",
                train_args.get(
                    "n_save_models", rl_agent_params.get("n_save_models", 10)
                ),
            )
        )
        tolerance = float(
            env_params.get("tolerance", rl_agent_params.get("tolerance", 0.0))
        )
        equation_params = train_args.get("equation_params", [])
        env = EnvRLOptimizer(
            optimizers=optimizers_dict,
            equation_params=equation_params,
            callbacks=None,
            AE_model_params=AE_model_params,
            AE_train_params=AE_train_params,
            loss_surface_params=loss_surface_params,
            n_save_models=n_save_models,
            tolerance=tolerance,
        )
        env.configure_chain_reward(
            alpha=env_params.get(
                "chain_reward_alpha",
                rl_agent_params.get("chain_reward_alpha", 0.2),
            ),
            dense_clip=env_params.get(
                "chain_reward_dense_clip",
                rl_agent_params.get("chain_reward_dense_clip", 5.0),
            ),
            success_bonus=env_params.get(
                "chain_success_bonus",
                rl_agent_params.get("chain_success_bonus", 10.0),
            ),
            fail_penalty=env_params.get(
                "chain_fail_penalty",
                rl_agent_params.get("chain_fail_penalty", -5.0),
            ),
        )

        state_shape = get_state_shape(loss_surface_params)

        def zero_state(shape=state_shape):
            z = torch.zeros(shape, device=device)
            return {
                "loss_total": z.clone(),
                "loss_oper": z.clone(),
                "loss_bnd": z.clone(),
            }

        runtimes.append(RLTaskRuntime(
            task_id=task_id,
            get_model=get_model,
            model=model,
            loss_weights=loss_weights,
            train_args=train_args,
            env=env,
            zero_state=zero_state,
            AE_model_params=AE_model_params,
            AE_train_params=AE_train_params,
            loss_surface_params=loss_surface_params,
            env_params={
                **env_params,
                "n_save_models": n_save_models,
                "tolerance": tolerance,
            },
            buffer_params=buffer_params,
        ))

    reference_action_space = runtimes[0].env.action_space
    reference_observation_space = runtimes[0].env.observation_space
    for runtime in runtimes[1:]:
        if runtime.env.action_space != reference_action_space:
            raise ValueError(
                "All tasks must use the same optimizer action space; "
                f"task {runtime.task_id!r} has {runtime.env.action_space!r}, "
                f"expected {reference_action_space!r}"
            )
        if runtime.env.observation_space != reference_observation_space:
            raise ValueError(
                "All tasks must use the same observation space; "
                f"task {runtime.task_id!r} has "
                f"{runtime.env.observation_space!r}, expected "
                f"{reference_observation_space!r}"
            )
    return runtimes


def run_multi_task_deepxde_rl_training(
    *, task_configs, rl_agent_params, optimizers_dict, save_path, device, seed
):
    runtimes = _build_task_runtimes(
        task_configs, rl_agent_params, optimizers_dict, device
    )
    first_runtime = runtimes[0]
    rl_agent = DQNAgent(
        first_runtime.env.observation_space,
        first_runtime.env.action_space,
        optimizer_dict=optimizers_dict,
        memory_size=rl_agent_params["rl_buffer_size"],
        gamma=rl_agent_params["gamma"],
        lr=rl_agent_params["lr"],
        device=device,
        batch_size=rl_agent_params["rl_batch_size"],
        n_transitions_reinit=rl_agent_params["n_transitions_reinit"],
        include_terminal_starts=rl_agent_params.get(
            "include_terminal_starts", False
        ),
        use_prioritized_replay=rl_agent_params.get(
            "use_prioritized_replay", True
        ),
        use_soft_watkins=rl_agent_params.get("use_soft_watkins", True),
        use_trust_region_masking=rl_agent_params.get(
            "use_trust_region_masking", True
        ),
        train_all_suffixes=rl_agent_params.get("train_all_suffixes", False),
        network_normalization=rl_agent_params.get(
            "network_normalization", "batchnorm"
        ),
        group_norm_groups=rl_agent_params.get("group_norm_groups", 8),
        soft_watkins_lambda=rl_agent_params.get("soft_watkins_lambda", 0.95),
        soft_watkins_kappa=rl_agent_params.get("soft_watkins_kappa", 0.7),
        soft_watkins_seq_len=rl_agent_params.get("soft_watkins_seq_len", 12),
        exp=rl_agent_params["exp"],
        model_snapshot_dir=f"{save_path}/rl_model_snapshots",
    )

    replay_buffers = {}
    preflight_metrics = {}
    for runtime in runtimes:
        params = runtime.buffer_params
        replay_buffer = rl_agent.new_replay_buffer(
            capacity=rl_agent_params["rl_buffer_size"]
        )
        replay_buffer = collect_all_comet_transitions(
            replay_buffer,
            max_exps_last=params.get("max_exps_last", 200),
            duration_grater_hours=params.get("duration_grater_hours", 0.07),
            tolerance=runtime.env_params["tolerance"],
            prev_tol=params.get("prev_tol", 0.0),
            use_tol=params.get("use_tol", True),
            new_tol=params.get("new_tol", False),
            use_log_state=params.get("log_key", False),
            proj_name=params.get("proj_name"),
            num_workers=rl_agent_params.get("num_workers"),
            reset_success_done_to_failure=params.get(
                "reset_success_done_to_failure", False
            ),
            recompute_chain_rewards=params.get("recompute_chain_rewards", False),
            set_reward_from_next_loss=params.get(
                "set_reward_from_next_loss", False
            ),
            recover_current_loss_from_solver_models=params.get(
                "recover_current_loss_from_solver_models", False
            ),
            dde_pde_model=params.get(
                "dde_pde_model",
                runtime.loss_surface_params.get("dde_pde_model"),
            ),
        )
        if len(replay_buffer) == 0:
            raise RuntimeError(
                f"Replay buffer for task {runtime.task_id!r} is empty "
                f"(project={params.get('proj_name')!r})"
            )
        replay_buffers[runtime.task_id] = replay_buffer
        preflight_metrics[runtime.task_id] = _replay_preflight_summary(
            runtime.task_id, replay_buffer
        )
        _log_replay_action_diagnostics(
            rl_agent, replay_buffer=replay_buffer, task_id=runtime.task_id
        )

    rl_agent.set_replay_buffers(replay_buffers)
    quotas = rl_agent.replay_batch_quotas()
    for task_id, quota in quotas.items():
        if len(replay_buffers[task_id]) < quota:
            raise RuntimeError(
                f"Not enough replay transitions for task {task_id!r}: "
                f"{len(replay_buffers[task_id])} < batch quota {quota}"
            )
    print(f"Balanced replay batch quotas: {quotas}")

    exp = rl_agent_params["exp"]
    if exp is not None:
        flat_preflight_metrics = {}
        for task_id, metrics in preflight_metrics.items():
            for metric_name, value in metrics.items():
                flat_preflight_metrics[
                    f"replay/{task_id}/{metric_name}"
                ] = value
        exp.log_metrics(flat_preflight_metrics, step=0)

    offline_pretrain_steps = int(rl_agent_params.get("offline_pretrain_steps", 0))
    offline_pretrain_iters = int(rl_agent_params.get("offline_pretrain_iters", 5))
    if offline_pretrain_steps > 0:
        print(
            "\nStarting balanced multi-task offline RL pretraining: "
            f"steps={offline_pretrain_steps}, "
            f"iters_per_step={offline_pretrain_iters}."
        )
        for step in range(1, offline_pretrain_steps + 1):
            loss_optim, loss_param = rl_agent.optim_(iters=offline_pretrain_iters)
            rl_agent.steps_done += 1
            if not loss_optim or not loss_param:
                raise RuntimeError(
                    f"Offline pretraining stopped at step {step}: no updates were made"
                )
            print(
                f"[offline {step}/{offline_pretrain_steps}] "
                f"optim_loss_mean={np.mean(loss_optim):.6f}, "
                f"param_loss_mean={np.mean(loss_param):.6f}"
            )
        for runtime in runtimes:
            _print_offline_greedy_chain_diagnostic(
                rl_agent,
                replay_buffer=replay_buffers[runtime.task_id],
                task_id=runtime.task_id,
            )
        rl_agent.reinit_target()
        rl_agent.transition_counter = 0

    rl_agent.start_epsilon_schedule()
    print(
        "Epsilon schedule starts at global metric step "
        f"{rl_agent.epsilon_step_offset}; first online interaction uses step 0."
    )

    policy_eval_config = rl_agent_params.get("policy_evaluation", {})
    policy_eval_enabled = bool(policy_eval_config.get("enabled", False))
    policy_eval_every = int(policy_eval_config.get("every_actions", 100))
    if policy_eval_enabled and policy_eval_every <= 0:
        raise ValueError("policy_evaluation.every_actions must be positive")
    next_policy_eval_step = policy_eval_every

    scheduler_rng = make_task_scheduler(seed)
    task_by_id = {runtime.task_id: runtime for runtime in runtimes}
    task_ids = list(task_by_id)
    n_trajectories = int(rl_agent_params["n_trajectories"])
    agent_min_buffer = int(rl_agent_params["agent_min_buffer"])

    for trajectory_i in range(n_trajectories):
        task_id = choose_task_id(task_ids, scheduler_rng)
        runtime = task_by_id[task_id]
        model = runtime.model
        env = runtime.env
        train_args = runtime.train_args
        task_save_path = os.path.join(save_path, task_id)
        os.makedirs(task_save_path, exist_ok=True)

        if hasattr(model.net, "apply"):
            model.net.apply(reinit_torch_weights)

        state = runtime.zero_state()
        prev_reward = -1.0
        last_opt = None
        same_opt_streak = 0
        optimizers_history = []
        rl_penalty = 0
        total_reward = 0.0
        trajectory_transitions = []
        trajectory_losses = []
        final_done = 0

        print(
            "\n############################################################################"
            f"\nStarting trajectory {trajectory_i + 1}/{n_trajectories} "
            f"for task={task_id!r} with a new initial point."
        )

        for t in itertools.count():
            action, action_raw, is_model = rl_agent.select_action(state)
            agent_step = rl_agent.steps_done
            action_raw[2]["epochs"] = action_raw[1]
            action_raw = (action_raw[0], action_raw[2])

            if last_opt == action["type"]:
                same_opt_streak += 1
            else:
                same_opt_streak = 0
            last_opt = action["type"]

            print("Action by model" if is_model else "Action by epsilon-greedy")
            print(f"\naction = {action}")

            chunk_iters = int(action["epochs"])
            torch_opt = _build_torch_optimizer(
                action["type"], model.net.parameters(), action, model=model.net
            )
            model.compile(torch_opt, loss_weights=runtime.loss_weights)
            model.optimizer = torch_opt
            saver = ModelSaverCallback(
                total_iterations=chunk_iters,
                n_save_models=runtime.env_params["n_save_models"],
            )
            callbacks = list(train_args.get("callbacks", [])) + [saver]
            display_every = int(train_args.get("display_every", 100))

            print(
                "\n===========================================================================\n"
                f"\nRL agent training: task={task_id!r}, step {t + 1}."
                f"\nTime: {datetime.datetime.now()}."
                f"\nUsing optimizer: {action['type']} for {action['epochs']} epochs."
                f"\nTotal Reward = {total_reward}.\n"
            )
            model.train(
                iterations=chunk_iters,
                display_every=display_every,
                callbacks=callbacks,
                model_save_path=task_save_path,
                save_model=False,
            )

            solver_models = saver.saved_models
            tester_callback = callbacks[0]
            rmse = tester_callback.rmse
            b_rmse = tester_callback.brmse
            train_loss = _extract_weighted_train_loss(model)
            transition_ready = False

            if np.isfinite(train_loss):
                print(f"Operator RMSE: {rmse}, Boundary RMSE: {b_rmse}")
                print(f"Weighted train loss: {train_loss}")
                old_raw_reward = float(
                    (rmse if np.isfinite(rmse) else 0.0)
                    + (b_rmse if np.isfinite(b_rmse) else 0.0)
                )
                env.solver_models = solver_models
                env.reward_params = {"loss": train_loss}
                env.rl_penalty = rl_penalty
                optimizers_history.append(action["type"])
                env.set_step_context(
                    prev_state=state,
                    step_i=t,
                    same_opt_streak=same_opt_streak,
                    is_model=is_model,
                    rl_opt_step=rl_agent.opt_step,
                    prev_reward_scalar=None if prev_reward == -1 else prev_reward,
                )
                next_state, reward_shaped, done, info = env.step()
                final_done = done
                transition_ready = True
                prev_reward = info["reward_scalar"]
                trajectory_transitions.append({
                    "state": state,
                    "next_state": next_state,
                    "solver_models": _serialize_solver_models(solver_models),
                    "action_raw": action_raw,
                    "agent_step": agent_step,
                    "done": done,
                    "opt_model_i": info["opt_model_i"],
                    "reward_scalar": float(info["reward_scalar"]),
                    "old_reward_model": float(reward_shaped.item()),
                    "old_raw_reward": old_raw_reward,
                    "current_loss": float(train_loss),
                })
                trajectory_losses.append(float(train_loss))
                total_reward += float(reward_shaped.item())
            else:
                done = -1
                final_done = -1
                reward_shaped = torch.tensor(-10.0, device=device)
                info = {"reward_scalar": 0.0, "opt_model_i": -1}
                print(
                    f"Invalid weighted train loss {train_loss}; "
                    "stopping trajectory with done=-1."
                )

            print(
                f"\nCurrent reward after {action['type']}: {info['reward_scalar']}.\n"
                f"Reward after shaping: {reward_shaped}\n"
                f"Total reward: {total_reward}.\ndone = {done}"
            )

            if rl_agent.replay_ready(agent_min_buffer):
                rl_agent.optim_(iters=rl_agent_params["agent_update_iters"])
            if transition_ready:
                state = next_state
            if done == 1:
                break
            if done == 0 and t == 10:
                rl_penalty = -1
            elif done == -1:
                rl_penalty = 0
                break

        if trajectory_transitions:
            if final_done == -1:
                trajectory_transitions[-1]["done"] = -1
            trajectory_rewards = env.compute_chain_rewards(
                losses=trajectory_losses, done=final_done
            )
            if len(trajectory_rewards) != len(trajectory_transitions):
                raise RuntimeError("Trajectory rewards and transitions differ in length")

            chain_total_reward = 0.0
            for tr, chain_reward in zip(
                trajectory_transitions, trajectory_rewards
            ):
                chain_reward = float(chain_reward)
                chain_total_reward += chain_reward
                rl_agent.push_memory((
                    tr["state"],
                    tr["next_state"],
                    tr["action_raw"],
                    chain_reward,
                    tr["done"],
                    chain_reward,
                    tr["opt_model_i"],
                ), task_id=task_id)

                step_done = tr["agent_step"]
                try:
                    file_path = os.path.join(
                        output_dir, f"transitions_{step_done}.pt"
                    )
                    entry = {
                        "task_id": task_id,
                        "state": tr["state"],
                        "next_state": tr["next_state"],
                        "solver_models": tr["solver_models"],
                        "action": tr["action_raw"],
                        "reward": tr["reward_scalar"],
                        "current_loss": tr["current_loss"],
                        "done": tr["done"],
                        "reward_model_raw": chain_reward,
                        "reward_model": chain_reward,
                        "reward_scheme": "env_chain_reward",
                        "old_reward_model": tr["old_reward_model"],
                        "old_raw_reward": tr["old_raw_reward"],
                        "opt_model_i": tr["opt_model_i"],
                    }
                    torch.save(entry, file_path)
                    if exp is not None:
                        exp.log_asset(
                            file_path,
                            file_name=f"entry_step_{step_done}.pt",
                            step=step_done,
                            overwrite=True,
                        )
                except Exception as exc:
                    print(exc)

            print(
                f"\nPushed trajectory to task={task_id!r}. "
                f"steps={len(trajectory_transitions)}, "
                f"final_loss={trajectory_losses[-1]}, final_done={final_done}, "
                f"chain_total_reward={chain_total_reward}\n"
            )
            if exp is not None:
                exp.log_metrics({
                    f"tasks/{task_id}/chain_final_loss": trajectory_losses[-1],
                    f"tasks/{task_id}/chain_total_reward": chain_total_reward,
                    f"tasks/{task_id}/chain_length": len(trajectory_transitions),
                    f"replay/{task_id}/transitions": len(
                        replay_buffers[task_id]
                    ),
                }, step=rl_agent.steps_done)
            if rl_agent.replay_ready(agent_min_buffer):
                rl_agent.optim_(iters=rl_agent_params["agent_update_iters"])

        online_steps = rl_agent.steps_done - rl_agent.epsilon_step_offset
        while policy_eval_enabled and online_steps >= next_policy_eval_step:
            for eval_runtime in runtimes:
                eval_task_path = os.path.join(save_path, eval_runtime.task_id)
                metrics = _evaluate_greedy_policy(
                    model_factory=eval_runtime.get_model,
                    rl_agent=rl_agent,
                    optimizers_dict=optimizers_dict,
                    equation_params=eval_runtime.train_args.get(
                        "equation_params", []
                    ),
                    AE_model_params=eval_runtime.AE_model_params,
                    AE_train_params=eval_runtime.AE_train_params,
                    loss_surface_params=eval_runtime.loss_surface_params,
                    n_save_models=eval_runtime.env_params["n_save_models"],
                    tolerance=eval_runtime.env_params["tolerance"],
                    zero_state=eval_runtime.zero_state,
                    display_every=int(
                        eval_runtime.train_args.get("display_every", 100)
                    ),
                    save_path=eval_task_path,
                    checkpoint_step=next_policy_eval_step,
                    config=policy_eval_config,
                )
                if exp is not None:
                    exp.log_metrics({
                        f"tasks/{eval_runtime.task_id}/{key}": value
                        for key, value in metrics.items()
                    }, step=next_policy_eval_step)
            next_policy_eval_step += policy_eval_every


def train_process_rl(data, save_path, device, seed, rl_agent_params):
    """
    drop-in replacement for train_process(...)
    """
    # hooked = HookedStdout(f"{save_path}/log.txt")
    # sys.stdout = hooked
    # sys.stderr = HookedStdout(f"{save_path}/logerr.txt", sys.stderr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random_seed = isinstance(seed, str) and seed.strip().lower() == "random"
    if not random_seed:
        dde.config.set_default_float("float32")
        # Seed before the PINN and DQN networks are constructed and before replay
        # sampling or epsilon-greedy actions can consume random state.
        dde.config.set_random_seed(int(seed))

    payload = dill.loads(data)

    # Historical non-RL training payload.
    if isinstance(payload, (tuple, list)) and len(payload) == 2:
        get_model, train_args = payload
        model = get_model()
        model.train(**train_args, model_save_path=save_path)
        return

    optimizers, task_configs = normalize_rl_training_payload(
        payload, rl_agent_params
    )
    run_multi_task_deepxde_rl_training(
        task_configs=task_configs,
        rl_agent_params=rl_agent_params,
        optimizers_dict=optimizers,
        save_path=save_path,
        device=device,
        seed=seed,
    )
