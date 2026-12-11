"""Short Adam probe: DeepXDE log vs PINNLossData on old and fresh points.

Run from repository root:
    python experiments/HeatConductivity/check_heat2d_cg_loss_consistency.py --steps 3
"""

import os

os.environ["DDEBACKEND"] = "pytorch"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import deepxde as dde
import numpy as np
import torch

from landscape_visualization._aux.PINN_loss_data import PINNLossData
from src.pde.heat import Heat2D_ComplexGeometry


def build_model(layers: list[int], datapath: str, point_divisor: int, optimizer: str = "adam"):
    # Match build_get_model_heat2d_complexgeometry in heat2d_complexgeometry_chain.py.
    pde = Heat2D_ComplexGeometry(datapath=datapath)
    if point_divisor != 1:
        pde.training_points(
            domain=pde.num_domain_points // point_divisor,
            boundary=pde.num_boundary_points // point_divisor,
            initial=pde.num_initial_points // point_divisor,
            test=pde.num_test_points // point_divisor,
        )
    net = dde.nn.FNN(layers, "tanh", "Glorot normal").float()
    weights = np.ones(pde.num_loss, dtype=float)
    for i, config in enumerate(pde.loss_config):
        if config["type"] in ("boundary", "initial"):
            weights[i] = 100.0
    model = pde.create_model(net)
    torch_optimizer = (
        torch.optim.Adam(model.net.parameters(), lr=1e-3)
        if optimizer == "adam" else torch.optim.LBFGS(
            model.net.parameters(), lr=1e-1, max_iter=10, line_search_fn="strong_wolfe"
        )
    )
    model.compile(torch_optimizer, loss_weights=weights)
    return model, weights


def loss_vector(model) -> np.ndarray:
    _, losses = model._outputs_losses(
        True, model.data.train_x, model.data.train_y, model.data.train_aux_vars
    )
    return np.asarray(losses, dtype=float)


def report(label: str, model, logged: np.ndarray | None = None) -> None:
    direct = loss_vector(model)
    pinn = PINNLossData(model, cache_points=True, use_train=True).evaluate()["loss_vec"].cpu().numpy()
    print(f"\n{label}: num_bcs={model.data.num_bcs}", flush=True)
    print("DeepXDE direct: ", np.array2string(direct, precision=8), "sum=", direct.sum(), flush=True)
    print("PINNLossData:   ", np.array2string(pinn, precision=8), "sum=", pinn.sum(), flush=True)
    print("max |direct-PINN|:", np.max(np.abs(direct - pinn)), flush=True)
    np.testing.assert_allclose(direct, pinn, rtol=1e-5, atol=1e-6)
    if logged is not None:
        print("DeepXDE log:    ", np.array2string(logged, precision=8), flush=True)
        print("max |log-PINN|:", np.max(np.abs(logged - pinn)), flush=True)
        np.testing.assert_allclose(logged, pinn, rtol=1e-5, atol=1e-6)
    report_big_circle_time_bins(model)


def reference_l2re(model) -> float:
    data = model.pde.ref_data
    valid = data[~np.isnan(data).any(axis=1)]
    x, y = valid[:, :model.pde.input_dim], valid[:, model.pde.input_dim:]
    predictions = []
    parameter = next(model.net.parameters())
    with torch.no_grad():
        for chunk in np.array_split(x, max(1, (len(x) + 8191) // 8192)):
            inputs = torch.as_tensor(chunk, dtype=parameter.dtype, device=parameter.device)
            predictions.append(model.net(inputs).detach().cpu().numpy())
    prediction = np.concatenate(predictions)
    return float(np.linalg.norm(prediction - y) / np.linalg.norm(y))


def report_big_circle_time_bins(model) -> None:
    # The second loss component is the initial condition; the third is big-circle Robin.
    counts = model.data.num_bcs
    begin, end = counts[0], counts[0] + counts[1]
    X = model.data.train_x_bc[begin:end]
    inputs = torch.as_tensor(X).requires_grad_()
    outputs = model.net(inputs)
    errors = model.data.bcs[1].error(X, inputs, outputs, 0, len(X))
    residual = errors.detach().cpu().numpy().reshape(-1)
    print("big-circle Robin weighted MSE by time (same loss weight 100):", flush=True)
    print(f"  all: n={len(X)}, loss={100 * np.mean(residual ** 2):.8g}", flush=True)
    for name, mask in (
        ("t < 0.05", X[:, -1] < 0.05),
        ("0.05 <= t < 0.2", (X[:, -1] >= 0.05) & (X[:, -1] < 0.2)),
        ("t >= 0.2", X[:, -1] >= 0.2),
    ):
        if mask.any():
            print(f"  {name}: n={mask.sum()}, loss={100 * np.mean(residual[mask] ** 2):.8g}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--optimizer", choices=("adam", "lbfgs"), default="lbfgs")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--datapath", type=str, default="ref/heat_complex.dat")
    parser.add_argument("--point-divisor", type=int, default=1,
                        help="Divide original point counts for a faster smoke test")
    parser.add_argument("--checkpoint", type=Path, help="Transition .pt: inspect its last solver model without training")
    parser.add_argument("--resamples", type=int, default=2,
                        help="Independent PDE point sets for --checkpoint")
    parser.add_argument("--boundary-only", action="store_true",
                        help="For --checkpoint, skip expensive full PDE loss and inspect Robin BC")
    args = parser.parse_args()
    if args.steps < 1 or args.point_divisor < 1 or args.resamples < 1:
        parser.error("--steps, --point-divisor and --resamples must be positive")
    width, depth = map(int, args.hidden_layers.split("*"))
    dde.config.set_default_float("float32")
    dde.config.set_random_seed(args.seed)
    layers = [3] + [width] * depth + [1]

    if args.checkpoint:
        transition = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        checkpoint = transition["solver_models"][-1]["state_dict"]
        for index in range(args.resamples):
            sampled, _ = build_model(layers, args.datapath, args.point_divisor, args.optimizer)
            sampled.net.load_state_dict(checkpoint, strict=True)
            if args.boundary_only:
                print(f"\nSaved checkpoint, point sample {index + 1}: num_bcs={sampled.data.num_bcs}")
                report_big_circle_time_bins(sampled)
            else:
                report(f"Saved checkpoint, point sample {index + 1}", sampled)
        return

    model, weights = build_model(layers, args.datapath, args.point_divisor, args.optimizer)
    print("layers:", layers, "loss weights:", weights, flush=True)
    print("Training", args.optimizer, "for", args.steps, "steps", flush=True)
    _, state = model.train(iterations=args.steps, display_every=max(1, args.steps // 5), save_model=False)
    snapshot = {key: value.detach().cpu().clone() for key, value in model.net.state_dict().items()}
    print("DeepXDE test loss (test PDE points, training BC points):",
          np.array2string(np.asarray(state.loss_test), precision=8), flush=True)
    report("Original training points", model, np.asarray(state.loss_train, dtype=float))
    print("Reference L2RE:", reference_l2re(model), flush=True)

    fresh, fresh_weights = build_model(layers, args.datapath, args.point_divisor, args.optimizer)
    np.testing.assert_array_equal(weights, fresh_weights)
    fresh.net.load_state_dict(snapshot, strict=True)
    common_x = torch.as_tensor(model.data.train_x[:32])
    with torch.no_grad():
        delta = (model.net(common_x) - fresh.net(common_x)).abs().max().item()
    print("\nmax prediction difference after checkpoint reload:", delta, flush=True)
    np.testing.assert_allclose(delta, 0, atol=1e-6)
    report("Fresh PDE points, same model weights", fresh)


if __name__ == "__main__":
    main()
