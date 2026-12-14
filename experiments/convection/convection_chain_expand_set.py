# run_convection_rl.py
import os, sys
os.environ["DDEBACKEND"] = "pytorch"
from comet_ml import start
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
api_key = os.getenv("COMET_API_KEY")

experiment = start(
    api_key=api_key,
    project_name="rlpinn-convection-beta-N-expand-set_comparison",
    workspace="saitama32",
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(PROJECT_ROOT)
import time
import argparse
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
        "description": "farm_transitions_convection_beta50_basic_RL_optimizer",
    }
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = str(v).strip().lower()
    if val in {"true", "True", "1", "yes", "y", "on"}:
        return True
    if val in {"false", "False", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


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


def main(seed_override=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="convection_beta50_rl")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--seeds", type=str, default="")

    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--plot-every", type=int, default=2000)

    parser.add_argument("--beta", type=float, default=50.0)
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=2 * np.pi)
    parser.add_argument("--t-min", type=float, default=0.0)
    parser.add_argument("--t-max", type=float, default=1.0)

    parser.add_argument("--n-trajectories", type=int, default=1000)
    parser.add_argument("--n-steps-max", type=int, default=1000)
    parser.add_argument("--state-h", type=int, default=26)
    parser.add_argument("--state-w", type=int, default=26)
    parser.add_argument("--n-save-models", type=int, default=10)
    parser.add_argument("--log_key", type=str2bool, nargs="?", const=True, default=False)
    parser.add_argument("--exp_key", type=str, default="7f7a91cef55d4aeba0e509024977456b")
    parser.add_argument("--model_step", type=int, default=None)

    parser.add_argument("--out", type=str, default="runs_single")

    args = parser.parse_args()
    if seed_override is not None:
        args.seed = int(seed_override)

    date_str = time.strftime("%m.%d-%H.%M.%S", time.localtime())
    save_path = os.path.join(args.out, f"{date_str}-{args.name}-beta{args.beta:g}")
    os.makedirs(save_path, exist_ok=True)

    pde_kwargs = {
        "beta": args.beta,
        "geom": (args.x_min, args.x_max),
        "time_domain": (args.t_min, args.t_max),
    }
    get_model = build_get_model_convection(args.hidden_layers, **pde_kwargs)
    get_model_rec = build_get_model_convection(args.hidden_layers, **pde_kwargs)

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
        "log_key": args.log_key,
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
        "tolerance": 0.0,
        "prev_tol": 0,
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
        "lr": args.lr,
        "exp": experiment,
        "log_key": args.log_key,
        "proj_name": "rlpinn-convection-beta50-farm-transitions",
    }
    comparison_params = {
        "seed": args.seed,
        "total_epochs": 7000,
        "experiment_key": args.exp_key,
        "agent_model_step": args.model_step,
        "multi_pde_comparison": True,
        "agent_optimizing_status": "all_epoch",
    }

    experiment.log_parameters(
        {
            **rl_agent_params,
            "beta": args.beta,
            "x_min": args.x_min,
            "x_max": args.x_max,
            "t_min": args.t_min,
            "t_max": args.t_max,
            "hidden_layers": args.hidden_layers,
        }
    )
    experiment.log_parameters(comparison_params)

    data = dill.dumps(
        (
            get_model,
            train_args,
            optimizers,
            AE_model_params,
            AE_train_params,
            loss_surface_params,
            comparison_params,
        )
    )
    train_process_rl(
        data=data,
        save_path=save_path,
        device=0,
        seed=args.seed,
        rl_agent_params=rl_agent_params,
        comparison_params=comparison_params,
    )


if __name__ == "__main__":
    seeds = [123, 234, 345, 456, 567, 678, 789, 890, 901, 1012]
    seed_parser = argparse.ArgumentParser(add_help=False)
    seed_parser.add_argument("--seeds", type=str, default="")
    seed_arg = seed_parser.parse_known_args()[0].seeds
    if seed_arg:
        seeds = [int(seed.strip()) for seed in seed_arg.split(",")]

    for seed in seeds:
        print(f"\nStarting experiment with seed = {seed}")
        main(seed_override=seed)
