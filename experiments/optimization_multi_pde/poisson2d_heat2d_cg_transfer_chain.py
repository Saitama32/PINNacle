import os
os.environ["DDEBACKEND"] = "pytorch"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import dill
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

import torch
import copy
import deepxde as dde
import numpy as np

from comet_config import start_comet_experiment
from rl_trainer import train_process_rl
from src.pde.heat import Heat2D_ComplexGeometry
from src.pde.poisson import PoissonBoltzmann2D
from src.utils.args import parse_hidden_layers
from src.utils.callbacks import LossCallback, PlotCallback, TesterCallback


def build_get_model(pde_factory, hidden_layers, **pde_kwargs):
    def get_model():
        pde = pde_factory(**pde_kwargs)
        layers = [pde.input_dim] + parse_hidden_layers(
            argparse.Namespace(hidden_layers=hidden_layers)
        ) + [pde.output_dim]
        net = dde.nn.FNN(layers, "tanh", "Glorot normal").float()
        loss_weights = np.ones(pde.num_loss, dtype=float)
        for index, config in enumerate(pde.loss_config):
            loss_weights[index] = 100.0 if config.get("type") in {
                "boundary", "initial", "ic"
            } else 1.0
        return pde.create_model(net), loss_weights
    return get_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="poisson2d_heat2d_cg_transfer")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="0")
    parser.add_argument("--hidden-layers", default="100*5")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--plot-every", type=int, default=2000)
    parser.add_argument("--n-trajectories", type=int, default=1000)
    parser.add_argument("--offline-pretrain-steps", type=int, default=500)
    parser.add_argument("--rl-buffer-size", type=int, default=10000)
    parser.add_argument("--buffer-num-workers", type=int, default=3)
    parser.add_argument("--n-save-models", type=int, default=10)
    parser.add_argument("--out", default="runs_multi_task")
    parser.add_argument("--pb-project", default="rlpinn-poisson-2d-cg-farm-transitions")
    parser.add_argument("--pb-tolerance", type=float, default=0.0002)
    parser.add_argument("--pb-datapath", default="ref/poisson_boltzmann2d.dat")
    parser.add_argument("--cg-datapath", default="ref/heat_complex.dat")
    args = parser.parse_args()

    experiment = start_comet_experiment(
        project_name="rlpinn-poisson2d-heat2d-cg-transfer-optimization"
    )
    experiment.log_parameters({
        "description": "multi-task transfer: PB2D + Heat2D-CG",
        "task_ids": ["poisson_boltzmann_2d", "heat2d_cg"],
    })

    device = "cuda" if torch.cuda.is_available() else "cpu"
    optimizers = {
        "Adam": {
            "lr": [1e-2, 1e-3, 1e-4],
            "epochs": [100, 1000, 2500],
        },
        "LBFGS": {
            "lr": [1, 5e-1, 1e-1],
            "epochs": [100, 500, 1000],
        },
        "PSO": {
            "lr": [0.0, 1e-3, 1e-4],
            "epochs": [100, 200, 300],
        },
    }
    AE_model_params = {
        "mode": "NN",
        "num_of_layers": 3,
        "layers_AE": [991, 125, 15],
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
        "log_key": False,
    }
    loss_surface_params = {
        "loss_types": ["loss_total", "loss_oper", "loss_bnd"],
        "every_nth": 1,
        "num_of_layers": 3,
        "layers_AE": [991, 125, 15],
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

    pb = build_get_model(
        PoissonBoltzmann2D, args.hidden_layers, datapath=args.pb_datapath,
    )
    pb_rec = build_get_model(
        PoissonBoltzmann2D, args.hidden_layers, datapath=args.pb_datapath,
    )
    cg = build_get_model(
        Heat2D_ComplexGeometry, args.hidden_layers, datapath=args.cg_datapath,
    )
    cg_rec = build_get_model(
        Heat2D_ComplexGeometry, args.hidden_layers, datapath=args.cg_datapath,
    )
    tasks = []
    task_specs = [

        (
            "heat2d_cg",
            cg,
            cg_rec,
            "rlpinn-heat-2d-cg-tolerance-corrected",
            0.02614,
            False,
            True,
        ),
        (
            "poisson_boltzmann_2d",
            pb,
            pb_rec,
            "rlpinn-poisson-boltzmann2d-loss-chain-tolerance",
            0.039669186,
            False,
            True,
        ),
    ]
    for (
        task_id,
        get_model,
        get_model_rec,
        project_name,
        tolerance,
        use_tol,
        new_tol,
    ) in task_specs:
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
        tasks.append({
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
                "prev_tol": 0.0,
                "use_tol": use_tol,
                "new_tol": new_tol,
                "log_key": False,
                "recompute_chain_rewards": True,
                "set_reward_from_next_loss": task_id == "heat2d_cg",
                "max_exps_last": 200,
                "duration_grater_hours": 0.0 if task_id == "heat2d_cg" else 0.07,
            },
        })
    rl_agent_params = {
        "n_trajectories": args.n_trajectories,
        "rl_buffer_size": args.rl_buffer_size,
        "num_workers": args.buffer_num_workers,
        "rl_batch_size": 32,
        "n_transitions_reinit": 2000,
        "gamma": 0.9,
        "agent_min_buffer": 32,
        "agent_update_iters": 5,
        "offline_pretrain_steps": args.offline_pretrain_steps,
        "offline_pretrain_iters": 5,
        "include_terminal_starts": True,
        "recompute_chain_rewards": True,
        "lr": args.lr,
        "exp": experiment,
    }
    experiment.log_parameters({
        **rl_agent_params,
        "seed": args.seed,
        **{f"tasks/{task['task_id']}/project": task["buffer_params"]["proj_name"] for task in tasks},
        **{f"tasks/{task['task_id']}/tolerance": task["env_params"]["tolerance"] for task in tasks},
    })

    date_str = time.strftime("%m.%d-%H.%M.%S")
    save_path = os.path.join(
        args.out, f"{date_str}-{args.name}-seed{args.seed}"
    )
    os.makedirs(save_path, exist_ok=True)
    data = dill.dumps({"version": 2, "optimizers": optimizers, "tasks": tasks})
    train_process_rl(data, save_path, args.device, args.seed, rl_agent_params)


if __name__ == "__main__":
    main()
