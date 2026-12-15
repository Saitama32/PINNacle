"""Weighted MSE evaluated on all original DeepXDE train_x rows.

Optional spatial bins SUM the weighted contributions after evaluation,
without subsampling or averaging residuals before squaring. Periodic pair
contributions are split between their endpoints. Summing each channel
recovers its scalar loss before state log transforms.
"""
import numpy as np
import torch
import deepxde as dde


class ResidualMapEvaluator:
    def __init__(self, model, points=None, grid_shape=None):
        self.model = model
        self.X, self.y, self.aux = model.data.train_next_batch(None)
        if points is not None:
            # Reuse the exact collocation points across successive landscapes.
            for name, value in points.items():
                setattr(model.data, name, value)
            self.X = model.data.train_x
        self.points = {name: getattr(model.data, name) for name in
                       ("train_x", "train_x_all", "train_x_bc", "num_bcs")}
        self.bounds = np.asarray(model.pde.bbox).reshape(-1, 2)
        if self.bounds.shape != (2, 2) or np.any(np.diff(self.bounds) <= 0):
            raise ValueError("Residual maps currently support 2D rectangular task domains.")
        self.grid_shape = tuple(grid_shape) if grid_shape is not None else None
        self.bin_index = None
        if self.grid_shape is not None:
            if len(self.grid_shape) != 2 or any(int(n) != n or n < 1 for n in self.grid_shape):
                raise ValueError("Residual grid shape must contain two positive integers.")
            self.grid_shape = tuple(map(int, self.grid_shape))
            unit = (self.X - self.bounds[:, 0]) / np.diff(self.bounds).ravel()
            # Equal-width cells; the upper domain edge belongs to the last cell.
            cells = np.floor(unit * np.asarray(self.grid_shape)).astype(np.int64)
            cells = np.clip(cells, 0, np.asarray(self.grid_shape) - 1)
            self.bin_index = np.ravel_multi_index(cells.T, self.grid_shape)

    def _aggregate(self, values):
        if self.bin_index is None:
            return values
        result = np.zeros(int(np.prod(self.grid_shape)), dtype=np.float32)
        np.add.at(result, self.bin_index, values)
        return result

    @property
    def point_features(self):
        """Normalized coordinates and PDE/BC presence, per row or grid cell."""
        coords = 2 * (self.X - self.bounds[:, 0]) / np.diff(self.bounds).ravel() - 1
        masks = np.zeros((len(self.X), 2), dtype=np.float32)
        boundary_end = sum(self.model.data.num_bcs)
        masks[boundary_end:, 0] = 1
        masks[:boundary_end, 1] = 1
        if self.grid_shape is not None:
            axes = [2 * (np.arange(n) + 0.5) / n - 1 for n in self.grid_shape]
            coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
            masks = np.stack([self._aggregate(masks[:, i]) > 0 for i in range(2)], axis=1)
        return torch.from_numpy(np.concatenate((coords, masks), axis=1).astype(np.float32))

    def evaluate(self):
        model = self.model
        parameter = next(model.net.parameters())
        x = torch.as_tensor(self.X, dtype=parameter.dtype, device=parameter.device).requires_grad_()
        errors = [None] * (model.pde.num_pde + len(model.data.bcs))

        def capture_component(index):
            def capture(_, error):
                errors[index] = error.detach().cpu().numpy()
                return error.square().mean()
            return capture

        try:
            with torch.enable_grad():
                model.net.train()
                outputs = model.net(x)
                model.data.losses_train(None, outputs,
                                        [capture_component(i) for i in range(len(errors))], x, model)
        finally:
            dde.grad.clear()
        weights = model.losshistory.loss_weights
        if weights is None:
            weights = np.ones(len(errors))
        num_pde = model.pde.num_pde
        starts = np.cumsum([0] + model.data.num_bcs)
        oper = np.zeros(len(self.X), dtype=np.float32)
        bnd = np.zeros_like(oper)
        for k, error in enumerate(errors):
            if error is None:
                raise ValueError("Residual maps require pointwise MSE callbacks for every loss component.")
            if not error.size:
                raise ValueError("Cannot build a residual map from an empty constraint.")
            values = error.reshape(len(error), -1)
            values = (values ** 2).sum(axis=1) * (float(weights[k]) / error.size)
            if k < num_pde:
                oper[starts[-1]:] += values
            else:
                j = k - num_pde
                coords = self.X[starts[j]:starts[j + 1]]
                if isinstance(model.data.bcs[j], dde.icbc.PeriodicBC):
                    half = len(coords) // 2
                    bnd[starts[j]:starts[j] + half] += values / 2
                    bnd[starts[j] + half:starts[j + 1]] += values / 2
                else:
                    if len(coords) != len(values):
                        raise ValueError("Unsupported boundary residual point layout.")
                    bnd[starts[j]:starts[j + 1]] += values
        oper, bnd = self._aggregate(oper), self._aggregate(bnd)
        return {"loss_total": torch.from_numpy(oper + bnd),
                "loss_oper": torch.from_numpy(oper), "loss_bnd": torch.from_numpy(bnd)}
