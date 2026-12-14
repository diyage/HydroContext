"""Adaptive discharge scaling conditioned on training-period basin statistics."""

import torch
from torch import nn


class HydroAffine(nn.Module):
    """Blend the regional prediction with a basin-conditioned affine prediction."""

    def __init__(self, reverse_normalizer, hidden_size, num_attributes):
        super().__init__()
        self.reverse_normalizer = reverse_normalizer
        self.calibration = nn.Sequential(
            nn.Linear(hidden_size + num_attributes + 2, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.calibration[-1].weight)
        with torch.no_grad():
            self.calibration[-1].bias.copy_(torch.tensor([0.0, 0.0, -1.4]))

    def forward(self, basin_ind, y_hat, hs_output, x_s_global_norm):
        regional = self.reverse_normalizer(basin_ind, y_hat, hs_output, x_s_global_norm)
        normalizer = self.reverse_normalizer
        center = normalizer.y_center_local[basin_ind].view(-1, 1, 1)
        scale = normalizer.y_scale_local[basin_ind].view(-1, 1, 1).clamp_min(1e-8)
        global_scale = normalizer.y_scale_global.clamp_min(1e-8)
        relative_center = (center - normalizer.y_center_global) / global_scale
        relative_scale = (scale / global_scale).log().clamp(-8, 8)
        static = torch.cat((x_s_global_norm.unsqueeze(1), relative_center, relative_scale), dim=-1)
        features = torch.cat((hs_output, static.expand(-1, hs_output.shape[1], -1)), dim=-1)
        shift, log_gain, mix = self.calibration(features).chunk(3, dim=-1)
        local = center + scale * (y_hat * log_gain.tanh().exp() + shift.tanh())
        return torch.lerp(regional, local, mix.sigmoid())
