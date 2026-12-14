"""Flow-regime-conditioned residual correction for Adaptive discharge."""

import torch
from torch import nn


class HydroRegime(nn.Module):
    """Add a basin-scaled mixture of discharge corrections after denormalization."""

    def __init__(self, adaptive_output, hidden_size, static_size, statistics):
        super().__init__()
        self.adaptive_output = adaptive_output
        local_scale = statistics["y_scale_local"].reshape(-1)
        global_scale = statistics["y_scale_global"].reshape(())
        self.register_buffer("flow_scale", local_scale.clamp_min(global_scale * 0.05))
        self.state = nn.Linear(hidden_size, 48)
        self.basin = nn.Linear(static_size, 48, bias=False)
        self.flow = nn.Linear(1, 48, bias=False)
        # Separate correction experts for low, typical, and high predicted discharge.
        self.experts = nn.Sequential(nn.SiLU(), nn.Linear(48, 3))
        nn.init.zeros_(self.experts[-1].weight)
        nn.init.zeros_(self.experts[-1].bias)
        self.regime_shift = nn.Linear(static_size, 1, bias=False)
        nn.init.zeros_(self.regime_shift.weight)
        self.register_buffer("regime_centers", torch.tensor([0.0, 0.75, 1.75]))

    def forward(self, basin_ind, y_hat, hs_output, x_s_global_norm):
        discharge = self.adaptive_output(basin_ind, y_hat, hs_output, x_s_global_norm)
        scale = self.flow_scale[basin_ind, None, None].clamp_min(1e-8)
        relative_flow = torch.asinh(discharge / scale)
        context = (
            self.state(hs_output)
            + self.basin(x_s_global_norm).unsqueeze(1)
            + self.flow(relative_flow)
        )
        shift = self.regime_shift(x_s_global_norm).tanh().unsqueeze(1)
        centers = self.regime_centers + 0.5 * shift
        gates = torch.softmax(-2 * (relative_flow - centers).square(), dim=-1)
        correction = (gates * self.experts(context)).sum(dim=-1, keepdim=True)
        return discharge + scale * correction * torch.hypot(relative_flow, torch.ones_like(relative_flow))
