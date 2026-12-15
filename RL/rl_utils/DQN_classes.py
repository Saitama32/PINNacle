import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class ConvEncoder(nn.Module):
    def __init__(
        self,
        in_channels=4,
        hidden_dim=128,
        normalization="batchnorm",
        group_norm_groups=8,
        residual_maps=False,
        residual_grid_shape=None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feature_dim = 128
        self.residual_grid_shape = tuple(residual_grid_shape) if residual_grid_shape is not None else None
        self.map_encoder = None
        if residual_maps:
            # Four loss channels + normalized x,t + PDE/BC masks per point.
            self.map_encoder = nn.Sequential(
                nn.Linear(in_channels + 4, 32), nn.ReLU(),
                nn.Linear(32, 16), nn.ReLU())
            if self.residual_grid_shape is not None:
                if len(self.residual_grid_shape) != 2 or any(
                    not isinstance(n, int) or n < 2 for n in self.residual_grid_shape
                ):
                    raise ValueError("Residual grid requires two integer dimensions >= 2.")
                self.map_encoder = nn.Sequential(
                    nn.Conv2d(in_channels + 4, 16, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool2d((2, 2)),
                    nn.Flatten(), nn.Linear(32 * 2 * 2, 32), nn.ReLU(),
                )
            in_channels = 32
        self.normalization = str(normalization).lower().replace("_", "")
        self.group_norm_groups = int(group_norm_groups)
        if self.normalization not in {"batchnorm", "groupnorm"}:
            raise ValueError(
                "normalization must be either 'batchnorm' or 'groupnorm', "
                f"got {normalization!r}"
            )
        if self.group_norm_groups <= 0:
            raise ValueError("group_norm_groups must be positive")
        if self.normalization == "groupnorm":
            invalid_channels = [
                channels
                for channels in (32, 64, 128)
                if channels % self.group_norm_groups != 0
            ]
            if invalid_channels:
                raise ValueError(
                    "group_norm_groups must divide every encoder channel "
                    f"count (32, 64, 128); got {self.group_norm_groups}"
                )

        self.backbone_1d = self._make_backbone(
            nn.Conv1d, nn.BatchNorm1d, in_channels
        )
        self.backbone_2d = self._make_backbone(
            nn.Conv2d, nn.BatchNorm2d, in_channels
        )
        self.backbone_3d = self._make_backbone(
            nn.Conv3d, nn.BatchNorm3d, in_channels
        )

        self.gap_1d = nn.AdaptiveAvgPool1d(1)
        self.gap_2d = nn.AdaptiveAvgPool2d(1)
        self.gap_3d = nn.AdaptiveAvgPool3d(1)

        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self._init_weights()

    def _encode_points(self, points):
        if self.residual_grid_shape is not None:
            # Flattened cells follow (x, t) row-major order from the evaluator.
            maps = points.transpose(1, 2).reshape(
                points.shape[0], points.shape[2], *self.residual_grid_shape)
            return self.map_encoder(maps)
        features = self.map_encoder(points)
        return torch.cat((features.mean(dim=1), features.amax(dim=1)), dim=-1)

    def _make_norm(self, batch_norm_cls, channels):
        if self.normalization == "batchnorm":
            return batch_norm_cls(channels)
        return nn.GroupNorm(self.group_norm_groups, channels)

    def _make_backbone(self, conv_cls, batch_norm_cls, in_channels):
        return nn.Sequential(
            conv_cls(in_channels, 32, kernel_size=3, stride=1, padding=1),
            self._make_norm(batch_norm_cls, 32),
            nn.ReLU(inplace=True),
            conv_cls(32, 64, kernel_size=3, stride=2, padding=1),
            self._make_norm(batch_norm_cls, 64),
            nn.ReLU(inplace=True),
            conv_cls(64, 128, kernel_size=3, stride=2, padding=1),
            self._make_norm(batch_norm_cls, 128),
            nn.ReLU(inplace=True),
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.dim() < 3:
            raise ValueError(
                f"Expected state tensor with shape (B, C, *spatial_dims), got {tuple(x.shape)}"
            )

        if self.map_encoder is not None:
            if x.dim() != 5 or x.shape[1] != 8:
                raise ValueError("Expected (B, 8, latent_x, latent_y, collocation_points).")
            b, c, lx, ly, n = x.shape
            if self.residual_grid_shape is not None:
                h, w = self.residual_grid_shape
                if n != h * w:
                    raise ValueError(f"Expected {h * w} residual cells, got {n}.")
            # Encode each task-domain map before convolving the latent grid.
            maps = x.permute(0, 2, 3, 4, 1).reshape(b * lx * ly, n, c)
            encoded = []
            for chunk in maps.split(128 if self.residual_grid_shape is not None else 8, dim=0):
                if self.training and torch.is_grad_enabled():
                    features = checkpoint(self._encode_points, chunk, use_reentrant=False)
                else:
                    features = self._encode_points(chunk)
                encoded.append(features)
            x = torch.cat(encoded).reshape(b, lx, ly, 32).permute(0, 3, 1, 2)

        spatial_ndim = x.dim() - 2
        if spatial_ndim == 1:
            x = self.backbone_1d(x)
            flat = self.gap_1d(x).view(x.size(0), -1)
        elif spatial_ndim == 2:
            x = self.backbone_2d(x)
            flat = self.gap_2d(x).view(x.size(0), -1)
        elif spatial_ndim == 3:
            x = self.backbone_3d(x)
            flat = self.gap_3d(x).view(x.size(0), -1)
        else:
            x = x.flatten(start_dim=2)
            x = self.backbone_1d(x)
            flat = self.gap_1d(x).view(x.size(0), -1)

        h = self.mlp(flat)
        return flat, h


class DuelingHead(nn.Module):
    def __init__(self, hidden_dim, n_actions):
        super().__init__()
        self.adv = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_actions),
        )
        self.val = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.fc_out_adv = self.adv[-1]

    def __getitem__(self, index):
        return self.adv[index]

    def forward(self, x):
        adv = self.adv(x)
        val = self.val(x)
        return val + adv - adv.mean(dim=1, keepdim=True)


class DQN_optim(nn.Module):
    def __init__(
        self,
        optim_n,
        in_channels=4,
        hidden_dim=128,
        normalization="batchnorm",
        group_norm_groups=8,
        residual_maps=False,
        residual_grid_shape=None,
    ):
        super().__init__()
        self.encoder = ConvEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            normalization=normalization,
            group_norm_groups=group_norm_groups,
            residual_maps=residual_maps,
            residual_grid_shape=residual_grid_shape,
        )
        self.head = DuelingHead(hidden_dim, optim_n)
        self.fc_optim_class = self.head.fc_out_adv

    def forward(self, x):
        _, h = self.encoder(x)
        q = self.head(h)
        return h, q


class DQN_params(nn.Module):
    def __init__(
        self,
        optimizer_dict,
        hidden_dim=128,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.optimizer_dict = optimizer_dict
        self.fc_param_by_opt = nn.ModuleDict()

        for opt_name, param_dict in optimizer_dict.items():
            self.fc_param_by_opt[opt_name] = nn.ModuleDict()
            for param_name, values in param_dict.items():
                self.fc_param_by_opt[opt_name][param_name] = DuelingHead(hidden_dim, len(values))

    def forward(self, h, optim_name_ar):
        if h.dim() != 2 or h.shape[-1] != self.hidden_dim:
            raise ValueError(
                "DQN_params expects the shared hidden representation with "
                f"shape (B, {self.hidden_dim}); got {tuple(h.shape)}"
            )
        if len(optim_name_ar) != h.shape[0]:
            raise ValueError(
                "optim_name_ar length must match the hidden-representation "
                f"batch size; got {len(optim_name_ar)} and {h.shape[0]}"
            )

        out = []
        for i, opt_name in enumerate(optim_name_ar):
            heads = self.fc_param_by_opt[opt_name]
            q_dict = {
                param_name: heads[param_name](h[i:i + 1]).squeeze(0)
                for param_name in heads
            }
            out.append(q_dict)
        return out
