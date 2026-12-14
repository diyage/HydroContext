"""Add forcing variability to the HydroContext antecedent embedding."""

import torch
from torch import nn
from torch.nn import functional as F

from adaptive_tool.hydro_context_v2 import HydroContextV2


class HydroContextV4(HydroContextV2):
    """Use the window mean and standard deviation of antecedent forcings."""

    def __init__(self, embedding, num_forcings, num_attributes):
        super().__init__(embedding, num_forcings, num_attributes)
        # Preserve the initialization and sampler RNG sequence of the v2 pilot.
        with torch.random.fork_rng(devices=[]):
            self.variability_projection = nn.Sequential(
                nn.Linear(len(self.lag_bands) * num_forcings + num_attributes, 24),
                nn.SiLU(),
                nn.Linear(24, self.dynamic_size, bias=False),
            )
            nn.init.zeros_(self.variability_projection[-1].weight)

    def forward(self, data):
        embedded = self.embedding(data)
        forcing = data["x_d"]
        steps = torch.arange(forcing.shape[1], device=forcing.device)
        prefix = F.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))
        squared_prefix = F.pad(forcing.detach().square().cumsum(dim=1), (0, 0, 1, 0))
        means, variability = [], []
        for recent_lag, old_lag in self.lag_bands:
            stop = (steps - recent_lag).clamp_min(0)
            start = (steps - old_lag).clamp_min(0)
            count = (stop - start).clamp_min(1).view(1, -1, 1)
            mean = (prefix.index_select(1, stop) - prefix.index_select(1, start)) / count
            second_moment = (
                squared_prefix.index_select(1, stop) - squared_prefix.index_select(1, start)
            ) / count
            variance = (second_moment - mean.detach().square()).clamp_min(0)
            means.append(mean)
            variability.append(variance.sqrt().log1p() * (count > 1))

        static = data["x_s"].unsqueeze(1).expand(-1, forcing.shape[1], -1)
        residual = self.history_projection(torch.cat([*means, static], dim=-1))
        residual = residual + self.variability_projection(torch.cat([*variability, static], dim=-1))
        residual = residual.tanh() * (steps > 0).view(1, -1, 1)

        dynamic, remaining = embedded.split(
            [self.dynamic_size, self.output_size - self.dynamic_size], dim=-1
        )
        return torch.cat((dynamic + residual.transpose(0, 1), remaining), dim=-1)
