"""Causal multiscale residual normalization for the adaptive backbones."""

import torch
from torch import nn

from adaptive_tool.adaptive_model import AdaptiveNormInputs


class HydroScale(AdaptiveNormInputs):
    """Condition the original normalization on recent and seasonal forcings."""

    def __init__(self, cfg, dataset_local_info, global_args):
        super().__init__(cfg, dataset_local_info, global_args)
        self.windows = (7, 30, 90)
        features = len(cfg.dynamic_inputs)
        self.context = nn.Linear((1 + len(self.windows)) * features, 32)
        self.condition = nn.Linear(len(cfg.static_attributes), 32)
        self.correction = nn.Linear(32, 2 * features)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, basin_ind, x_d_un_norm, x_s_global_norm):
        adaptive, elapsed = super().forward(basin_ind, x_d_un_norm, x_s_global_norm)
        forcing = (x_d_un_norm - self.x_d_center_global) / (self.x_d_scale_global + 1e-8)
        prefix = nn.functional.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))
        end = torch.arange(1, forcing.size(1) + 1, device=forcing.device)
        context = [forcing]
        for window in self.windows:
            start = (end - window).clamp_min(0)
            mean = (prefix[:, 1:] - prefix.index_select(1, start)) / (end - start)[None, :, None]
            context.append(mean)
        hidden = self.context(torch.cat(context, dim=-1))
        hidden = torch.tanh(hidden + self.condition(x_s_global_norm).unsqueeze(1))
        shift, log_scale = self.correction(hidden).chunk(2, dim=-1)
        return adaptive * torch.exp(0.5 * torch.tanh(log_scale)) + shift, elapsed
