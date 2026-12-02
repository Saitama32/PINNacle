# run_reaction_diffusion_rl.py
import os
import sys

os.environ["DDEBACKEND"] = "pytorch"

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from comet_config import start_comet_experiment
nu = 0.01
rho = 20.0
experiment = start_comet_experiment(
    project_name=f"rlpinn-reaction-diffusion-nu{nu}-rho{rho}-optimization-expand-set-v2",
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import argparse
import dill
import numpy as np
import torch
import deepxde as dde

from src.pde.reaction import ReactionDiffusion1D
from src.utils.args import parse_hidden_layers
from src.utils.callbacks import TesterCallback, PlotCallback, LossCallback
from rl_trainer import train_process_rl

experiment.log_parameters(
    {
        "param": "v_1",
        "reward_function": "v_2",
        "description": "configurable parameter-target ablation"
    }
)


def build_get_model_reaction_diffusion(hidden_layers: str, nu: float, rho: float):
    def get_model():
        pde = ReactionDiffusion1D(nu=nu, rho=rho)
        layers = [
            pde.input_dim,
            *parse_hidden_layers(argparse.Namespace(hidden_layers=hidden_layers)),
            pde.output_dim,
        ]
        net = dde.nn.FNN(layers, "tanh", "Glorot normal").float()

        loss_weights = np.ones(pde.num_loss, dtype=float)
        for i, c in enumerate(pde.loss_config):
            loss_type = c.get("type", "")
            if loss_type in ("boundary", "initial", "ic"):
                loss_weights[i] = 100.0
            elif loss_type == "pde":
                loss_weights[i] = 1.0
            else:
                loss_weights[i] = 1.0

        model = pde.create_model(net)
        return model, loss_weights

    return get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="reaction_diffusion_nu0_01_rho20_rl")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--soft-watkins-lambda", type=float, default=0.95)
    parser.add_argument("--soft-watkins-kappa", type=float, default=0.9)
    parser.add_argument("--soft-watkins-seq-len", type=int, default=12)
    parser.add_argument(
        "--correct-optimizer-trace-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use a_{t+n} to gate the (n+1)-step optimizer return. Disable "
            "only to reproduce the historical a_{t+n-1} indexing."
        ),
    )
    parser.add_argument(
        "--parameter-target-mode",
        choices=(
            "legacy",
            "global_one_step",
            "joint_soft_watkins",
            "per_parameter_soft_watkins",
        ),
        default="per_parameter_soft_watkins",
    )
    parser.add_argument(
        "--normalize-parameter-contribution",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average parameter loss and PER priority over action components.",
    )
    parser.add_argument(
        "--optimizer-loss-weight",
        type=float,
        default=1.0,
        help="Multiplier for the optimizer-head loss.",
    )
    parser.add_argument(
        "--parameter-loss-weight",
        type=float,
        default=1.0,
        help="Multiplier for the parameter-head loss.",
    )
    parser.add_argument(
        "--agent-optimizer",
        choices=("adam", "soap"),
        default="soap",
        help="Optimizer used to train the two DQN networks.",
    )
    parser.add_argument(
        "--network-normalization",
        choices=("batchnorm", "groupnorm"),
        default="groupnorm",
    )
    parser.add_argument("--group-norm-groups", type=int, default=8)
    parser.add_argument(
        "--train-all-suffixes",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--use-prioritized-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-soft-watkins",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-trust-region-masking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--plot-every", type=int, default=2000)

    parser.add_argument("--nu", type=float, default=nu)
    parser.add_argument("--rho", type=float, default=rho)

    parser.add_argument("--n-trajectories", type=int, default=1000)
    parser.add_argument("--n-steps-max", type=int, default=1000)
    parser.add_argument("--state-h", type=int, default=26)
    parser.add_argument("--state-w", type=int, default=26)
    parser.add_argument("--n-save-models", type=int, default=10)
    parser.add_argument("--out", type=str, default="runs_single")
    args = parser.parse_args()

    date_str = time.strftime("%m.%d-%H.%M.%S", time.localtime())
    save_path = os.path.join(
        args.out, f"{date_str}-{args.name}-seed{args.seed}"
    )
    os.makedirs(save_path, exist_ok=True)

    get_model = build_get_model_reaction_diffusion(args.hidden_layers, args.nu, args.rho)
    get_model_rec = build_get_model_reaction_diffusion(args.hidden_layers, args.nu, args.rho)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_args = {
        "iterations": 1,
        "display_every": args.log_every,
        "callbacks": [
            TesterCallback(log_every=args.log_every),
            PlotCallback(log_every=args.plot_every, fast=True),
            LossCallback(verbose=True),
        ],
        "n_trajectories": args.n_trajectories,
        "n_save_models": args.n_save_models,
        "operator_coeff": 1,
        "bnd_coeff": 1,
    }
    optimizers = {
        "Adam": {"lr": [1e-2, 1e-3, 1e-4], "epochs": [100, 1000, 2500]},
        "LBFGS": {"lr": [1, 5e-1, 1e-1], "epochs": [100, 500, 1000]},
        "PSO": {"lr": [0.0, 1e-3, 1e-4], "epochs": [100, 200, 300]},
        "SOAP": {"lr": [1e-2, 1e-3, 3e-4], "epochs": [100, 1000, 2500]},
        "Muon": {"lr": [2e-2, 1e-2, 5e-3], "epochs": [100, 1000, 2500]},
    }
    AE_model_params = {
        "mode": "NN",
        "num_of_layers": 3,
        "layers_AE": [
            991,
            125,
            15,
        ],
        "num_models": None,
        "from_last": False,
        "prefix": "model-",
        "every_nth": 1,
        "grid_step": 0.1,
        "d_max_latent": 2,
        "anchor_mode": "circle",
        "rec_weight": 10000.0,
        "anchor_weight": 0.0,
        "lastzero_weight": 0.0,
        "polars_weight": 0.0,
        "wellspacedtrajectory_weight": 0.0,
        "gridscaling_weight": 0.0,
        "device": device,
    }
    AE_train_params = {
        "first_RL_epoch_AE_params": {
            "epochs": 10000,
            "patience_scheduler": 4000,
            "cosine_scheduler_patience": 1200,
        },
        "other_RL_epoch_AE_params": {
            "epochs": 20000,
            "patience_scheduler": 4000,
            "cosine_scheduler_patience": 1200,
        },
        "batch_size": 32,
        "every_epoch": 100,
        "learning_rate": 5e-4,
        "resume": True,
        "finetune_AE_model": False,
        "log_key": True,
    }
    loss_surface_params = {
        "loss_types": ["loss_total", "loss_oper", "loss_bnd"],
        "every_nth": 1,
        "num_of_layers": 3,
        "layers_AE": [
            991,
            125,
            15,
        ],
        "batch_size": 32,
        "num_models": None,
        "from_last": False,
        "prefix": "model-",
        "loss_name": "loss_total",
        "x_range": [-1.25, 1.25, 25],
        "vmax": -1.0,
        "vmin": -1.0,
        "vlevel": 30.0,
        "key_models": None,
        "key_modelnames": None,
        "density_type": "CKA",
        "density_p": 2,
        "density_vmax": -1,
        "density_vmin": -1,
        "colorFromGridOnly": True,
        "img_dir": "",
        "dde_pde_model": get_model_rec,
    }
    rl_agent_params = {
        "n_save_models": args.n_save_models,
        "n_trajectories": args.n_trajectories,
        "tolerance": 0.0000672,
        "use_tol": False,
        "new_tol": True,
        "prev_tol": 0,
        "stuck_threshold": 10,
        "min_loss_change": 1e-7,
        "min_grad_norm": 1e-5,
        "rl_buffer_size": 10000,
        "rl_batch_size": 32,
        "n_transitions_reinit": 2000,
        "gamma": args.gamma,
        "rl_reward_method": "absolute",
        "reward_operator_coeff": 1,
        "reward_boundary_coeff": 1,
        "agent_min_buffer": 32,
        "agent_update_iters": 5,
        "epsilon_start": 0.95,
        "epsilon_end": 0.15,
        "epsilon_decay": 5000,
        "epsilon_random_steps": 64,
        "offline_pretrain_steps": 0,
        "offline_pretrain_iters": 5,
        "include_terminal_starts": True,
        "recompute_chain_rewards": True,
        "train_all_suffixes": args.train_all_suffixes,
        "use_prioritized_replay": args.use_prioritized_replay,
        "use_soft_watkins": args.use_soft_watkins,
        "use_trust_region_masking": args.use_trust_region_masking,
        # Parameter-head target:
        # "legacy" — one-step bootstrap through the same optimizer;
        # "global_one_step" — one-step bootstrap through the greedy optimizer;
        # "joint_soft_watkins" — one multi-step trace for the complete action;
        # "per_parameter_soft_watkins" — a separate multi-step trace for
        # each parameter, checking greediness of optimizer + that parameter.
        "parameter_target_mode": args.parameter_target_mode,
        # True averages parameter loss and its PER-priority contribution over
        # the number of parameter components; False preserves their sum.
        "normalize_parameter_contribution": (
            args.normalize_parameter_contribution
        ),
        # These weights affect backpropagation only. TD targets and PER
        # priorities keep their existing unweighted definitions.
        "optimizer_loss_weight": args.optimizer_loss_weight,
        "parameter_loss_weight": args.parameter_loss_weight,
        "network_normalization": args.network_normalization,
        "group_norm_groups": args.group_norm_groups,
        "soft_watkins_lambda": args.soft_watkins_lambda,
        "soft_watkins_kappa": args.soft_watkins_kappa,
        "soft_watkins_seq_len": args.soft_watkins_seq_len,
        "correct_optimizer_trace_index": (
            args.correct_optimizer_trace_index
        ),
        "agent_optimizer": args.agent_optimizer,
        "policy_evaluation": {
            "enabled": True,
            "every_actions": 100,
            "n_trajectories": 3,
            "max_actions_per_trajectory": 12,
        },
        "adaptive_tolerance": {
            "enabled": False,
            "warmup_transitions": 64,
            "elite_fraction": 0.05,
            "upward_factor": 1.30,
            "downward_min_relative_improvement": 0.05,
            "priority_recalc_batch_size": 256,
        },
        "lr": args.lr,
        "exp": experiment,
        "log_key": False,
        "proj_name": "rlpinn-reaction-diffusion-nu0-01-rho20-0-tolerance-expand-set",
    }
    experiment.log_parameters({
        **rl_agent_params,
        "nu": args.nu,
        "rho": args.rho,
        "hidden_layers": args.hidden_layers,
        "seed": args.seed,
    })

    data = dill.dumps(
        (
            get_model,
            train_args,
            optimizers,
            AE_model_params,
            AE_train_params,
            loss_surface_params,
        )
    )
    train_process_rl(
        data=data,
        save_path=save_path,
        device=args.device,
        seed=args.seed,
        rl_agent_params=rl_agent_params,
    )


if __name__ == "__main__":
    main()
