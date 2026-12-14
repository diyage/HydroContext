"""Basin-conditioned mixing of causal antecedent forcing summaries."""

import torch
from torch import nn
from torch.nn import functional as F


class HydroContextV3(nn.Module):
    """Learn distinct short, intermediate and long memory mixtures for each basin."""

    lag_bands = ((0, 1), (1, 3), (3, 7), (7, 14), (14, 30), (30, 60), (60, 180))

    def __init__(self, embedding, num_forcings, num_attributes):
        super().__init__()
        self.embedding = embedding
        self.dynamic_size = embedding.dynamics_output_size
        num_bands = len(self.lag_bands)
        self.lag_mixing = nn.Linear(num_attributes, 3 * num_bands)
        nn.init.zeros_(self.lag_mixing.weight)
        with torch.no_grad():
            self.lag_mixing.bias.copy_(torch.tensor([
                [2, 2, 0, -2, -3, -4, -4],
                [-2, -1, 2, 2, 0, -2, -3],
                [-4, -3, -2, 0, 1, 2, 1],
            ]).flatten())
        self.history_projection = nn.Sequential(
            nn.Linear(4 * num_forcings + num_attributes, 48),
            nn.SiLU(),
            nn.Linear(48, self.dynamic_size),
        )
        nn.init.zeros_(self.history_projection[-1].weight)
        nn.init.zeros_(self.history_projection[-1].bias)

    def forward(self, data):
        embedded = self.embedding(data)
        forcing = data["x_d"]
        static = data["x_s"]
        steps = torch.arange(forcing.shape[1], device=forcing.device)
        prefix = F.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))

        means, available = [], []
        for recent_lag, old_lag in self.lag_bands:
            stop = (steps - recent_lag).clamp_min(0)
            start = (steps - old_lag).clamp_min(0)
            count = stop - start
            sums = prefix.index_select(1, stop) - prefix.index_select(1, start)
            means.append(sums / count.clamp_min(1).view(1, -1, 1))
            available.append(count > 0)

        # Renormalize each mixture around windows available near sequence start.
        history = torch.stack(means, dim=-2)
        weights = self.lag_mixing(static).reshape(-1, 3, len(self.lag_bands)).softmax(dim=-1)
        mask = torch.stack(available, dim=-1).to(forcing.dtype)
        numerator = torch.einsum("bck,btkf->btcf", weights, history)
        denominator = torch.einsum("bck,tk->btc", weights, mask)
        context = (numerator / denominator.clamp_min(1e-8).unsqueeze(-1)).flatten(2)
        static_steps = static.unsqueeze(1).expand(-1, forcing.shape[1], -1)
        residual = self.history_projection(torch.cat((forcing, context, static_steps), dim=-1))
        residual = residual.tanh() * (steps > 0).view(1, -1, 1)

        dynamic, remaining = embedded.split(
            [self.dynamic_size, embedded.shape[-1] - self.dynamic_size], dim=-1
        )
        return torch.cat((dynamic + residual.transpose(0, 1), remaining), dim=-1)
