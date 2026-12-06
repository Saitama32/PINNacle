# run_convection_rl.py
import os
import sys

os.environ["DDEBACKEND"] = "pytorch"

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from comet_config import start_comet_experiment

experiment = start_comet_experiment(
    project_name="rlpinn-convection-beta40-beta60-transfer-optimization-expand-set",
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import argparse
import copy
import dill
import numpy as np
import torch
import deepxde as dde

from src.pde.convection import Convection1D
from src.utils.args import parse_hidden_layers
from src.utils.callbacks import TesterCallback, PlotCallback, LossCallback
from rl_trainer import train_process_rl

experiment.log_parameters(
    {
        "param": "v_1",
        "reward_function": "v_2",
        "description": "multi_task_convection_beta40_beta60_RL_optimizer",
    }
)


def build_get_model_convection(
    hidden_layers: str,
    beta: float,
    geom: tuple[float, float],
    time_domain: tuple[float, float],
):
    def get_model():
        pde = Convection1D(beta=beta, geom=geom, time=time_domain)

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
    parser.add_argument(
        "--name", type=str, default="convection_beta40_beta60_transfer_rl"
    )
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=1234)

    parser.add_argument("--hidden-layers", type=str, default="50*5")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--plot-every", type=int, default=2000)

    parser.add_argument(
        "--betas", type=float, nargs=2, default=[40.0, 60.0]
    )
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=2 * np.pi)
    parser.add_argument("--t-min", type=float, default=0.0)
    parser.add_argument("--t-max", type=float, default=1.0)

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

    device = "cuda" if torch.cuda.is_available() else "cpu"

    optimizers = {
        "Adam": {"lr": [1e-2, 1e-3, 1e-4], "epochs": [100, 1000, 2500]},
        "LBFGS": {"lr": [1, 5e-1, 1e-1], "epochs": [100, 500, 1000]},
        "PSO": {"lr": [0.0, 1e-3, 1e-4], "epochs": [100, 200, 300]},
        "SOAP": {"lr": [1e-2, 1e-3, 3e-4], "epochs": [100, 1000, 2500],},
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
    }

    rl_agent_params = {
        "n_trajectories": args.n_trajectories,
        "stuck_threshold": 10,
        "min_loss_change": 1e-7,
        "min_grad_norm": 1e-5,
        "rl_buffer_size": 10000,
        "rl_batch_size": 32,
        "n_transitions_reinit": 2000,
        "gamma": 0.9,
        "rl_reward_method": "absolute",
        "reward_operator_coeff": 1,
        "reward_boundary_coeff": 1,
        "agent_min_buffer": 32,
        "agent_update_iters": 5,
        "offline_pretrain_steps": 500,
        "offline_pretrain_iters": 5,
        "include_terminal_starts": True,
        "lr": args.lr,
        "exp": experiment,
    }

    task_configs = []
    task_log_params = {}
    for beta in args.betas:
        beta_label = f"{beta:g}"
        task_id = f"convection_beta{beta_label}"
        pde_kwargs = {
            "beta": beta,
            "geom": (args.x_min, args.x_max),
            "time_domain": (args.t_min, args.t_max),
        }
        get_model = build_get_model_convection(
            args.hidden_layers, **pde_kwargs
        )
        get_model_rec = build_get_model_convection(
            args.hidden_layers, **pde_kwargs
        )
        task_train_args = {
            "iterations": 1,
            "display_every": args.log_every,
            "callbacks": [
                TesterCallback(log_every=args.log_every),
                PlotCallback(log_every=args.plot_every, fast=True),
                LossCallback(verbose=True),
            ],
            "n_save_models": args.n_save_models,
            "operator_coeff": 1,
            "bnd_coeff": 1,
        }
        task_loss_surface_params = copy.deepcopy(loss_surface_params)
        task_loss_surface_params["dde_pde_model"] = get_model_rec
        project_name = (
            f"rlpinn-convection-beta{beta_label}-tolerance-expand-set"
        )
        tolerance = 0.076681697
        task_configs.append({
            "task_id": task_id,
            "get_model": get_model,
            "train_args": task_train_args,
            "AE_model_params": copy.deepcopy(AE_model_params),
            "AE_train_params": copy.deepcopy(AE_train_params),
            "loss_surface_params": task_loss_surface_params,
            "env_params": {
                "tolerance": tolerance,
                "n_save_models": args.n_save_models,
            },
            "buffer_params": {
                "proj_name": project_name,
                "prev_tol": 0,
                "use_tol": False,
                "new_tol": True,
                "log_key": False,
                "recompute_chain_rewards": True,
                "max_exps_last": 200,
            },
        })
        task_log_params.update({
            f"tasks/{task_id}/beta": beta,
            f"tasks/{task_id}/tolerance": tolerance,
            f"tasks/{task_id}/buffer_project": project_name,
        })

    experiment.log_parameters(
        {
            **rl_agent_params,
            **task_log_params,
            "x_min": args.x_min,
            "x_max": args.x_max,
            "t_min": args.t_min,
            "t_max": args.t_max,
            "hidden_layers": args.hidden_layers,
            "run_name": args.name,
            "seed": args.seed,
        }
    )

    data = dill.dumps({
        "version": 2,
        "optimizers": optimizers,
        "tasks": task_configs,
    })
    train_process_rl(
        data=data,
        save_path=save_path,
        device=args.device,
        seed=args.seed,
        rl_agent_params=rl_agent_params,
    )


if __name__ == "__main__":
    main()
