"""Antecedent forcing residual for the adaptive input embedding."""

import torch
from torch import nn
from torch.nn import functional as F


class HydroContextV2(nn.Module):
    """Add a basin-conditioned history term to the dynamic embedding."""

    def __init__(self, embedding, num_forcings, num_attributes):
        super().__init__()
        self.embedding = embedding
        self.output_size = embedding.output_size
        self.dynamic_size = embedding.dynamics_output_size
        self.lag_bands = ((0, 3), (3, 14), (14, 60))
        self.history_projection = nn.Sequential(
            nn.Linear(len(self.lag_bands) * num_forcings + num_attributes, 48),
            nn.SiLU(),
            nn.Linear(48, self.dynamic_size),
        )
        nn.init.zeros_(self.history_projection[-1].weight)
        nn.init.zeros_(self.history_projection[-1].bias)

    def forward(self, data):
        embedded = self.embedding(data)
        forcing = data["x_d"]
        steps = torch.arange(forcing.shape[1], device=forcing.device)
        prefix = F.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))
        history = []
        for recent_lag, old_lag in self.lag_bands:
            stop = (steps - recent_lag).clamp_min(0)
            start = (steps - old_lag).clamp_min(0)
            sums = prefix.index_select(1, stop) - prefix.index_select(1, start)
            count = (stop - start).clamp_min(1).view(1, -1, 1)
            history.append(sums / count)

        static = data["x_s"].unsqueeze(1).expand(-1, forcing.shape[1], -1)
        residual = self.history_projection(torch.cat([*history, static], dim=-1))
        residual = residual.tanh() * (steps > 0).view(1, -1, 1)
        dynamic, remaining = embedded.split(
            [self.dynamic_size, self.output_size - self.dynamic_size], dim=-1
        )
        return torch.cat((dynamic + residual.transpose(0, 1), remaining), dim=-1)
