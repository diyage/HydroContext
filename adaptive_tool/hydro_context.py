"""Causal context for basin-adaptive input normalization."""

import torch
from torch import nn
from torch.nn import functional as F


class HydroContext(nn.Module):
    """Refine adaptive forcing normalization using antecedent forcing means."""

    def __init__(self, adaptive_normalizer, num_forcings, num_attributes):
        super().__init__()
        self.adaptive_normalizer = adaptive_normalizer
        self.windows = (7, 30, 90)
        self.context = nn.Sequential(
            nn.Linear(num_forcings * (len(self.windows) + 1) + num_attributes, 48),
            nn.SiLU(),
            nn.Linear(48, 2 * num_forcings),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, basin_ind, x_d_un_norm, x_s_global_norm):
        adaptive, elapsed = self.adaptive_normalizer(basin_ind, x_d_un_norm, x_s_global_norm)
        center = self.adaptive_normalizer.x_d_center_global
        scale = self.adaptive_normalizer.x_d_scale_global
        forcing = (x_d_un_norm - center) / (scale + 1e-8)

        # At index t each mean ends at t-1. Use the available prefix at the start.
        steps = forcing.shape[1]
        prefix = F.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))
        end = torch.arange(steps, device=forcing.device)
        history = []
        for window in self.windows:
            start = (end - window).clamp_min(0)
            count = (end - start).clamp_min(1).view(1, -1, 1)
            history.append((prefix[:, :-1] - prefix.index_select(1, start)) / count)

        static = x_s_global_norm.unsqueeze(1).expand(-1, steps, -1)
        shift, log_gain = self.context(torch.cat([forcing, *history, static], dim=-1)).chunk(2, dim=-1)
        refined = adaptive * torch.exp(0.5 * log_gain.tanh()) + shift.tanh()
        return refined, elapsed
