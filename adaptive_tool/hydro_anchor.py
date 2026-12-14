"""Basin-conditioned normalization layers for the Adaptive backbones."""

import torch
from torch import nn


def _zero_initialized(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class HydroAnchorInputs(nn.Module):
    """Interpolate local and global z-scores independently for each forcing."""

    def __init__(self, cfg, statistics):
        super().__init__()
        for name in ("x_d_center_local", "x_d_scale_local", "x_d_center_global", "x_d_scale_global"):
            self.register_buffer(name, statistics[name].detach().clone())
        n_forcings = len(cfg.dynamic_inputs)
        self.gate = nn.Sequential(
            nn.Linear(n_forcings + len(cfg.static_attributes), 32),
            nn.SiLU(),
            _zero_initialized(nn.Linear(32, n_forcings)),
        )

    def forward(self, basin_ind, x_d_un_norm, x_s_global_norm):
        global_scale = self.x_d_scale_global.clamp_min(1e-8)
        global_z = (x_d_un_norm - self.x_d_center_global) / global_scale
        local_center = self.x_d_center_local[basin_ind, None]
        local_scale = torch.maximum(self.x_d_scale_local[basin_ind, None], 0.05 * global_scale)
        local_z = (x_d_un_norm - local_center) / local_scale
        static = x_s_global_norm[:, None].expand(-1, global_z.shape[1], -1)
        gate_input = torch.cat((global_z.clamp(-8.0, 8.0), static), dim=-1)
        local_weight = torch.sigmoid(self.gate(gate_input))
        return torch.lerp(global_z, local_z, local_weight), 0.0


class HydroAnchorOutputs(nn.Module):
    """Predict a state-dependent discharge location and scale around the basin prior."""

    def __init__(self, cfg, statistics):
        super().__init__()
        for name in ("y_center_local", "y_scale_local", "y_scale_global"):
            self.register_buffer(name, statistics[name].detach().clone())
        self.affine = nn.Sequential(
            nn.Linear(cfg.hidden_size + len(cfg.static_attributes), 32),
            nn.SiLU(),
            _zero_initialized(nn.Linear(32, 2)),
        )

    def forward(self, basin_ind, y_hat, hs_output, x_s_global_norm):
        static = x_s_global_norm[:, None].expand(-1, hs_output.shape[1], -1)
        center_shift, log_scale = self.affine(torch.cat((hs_output, static), dim=-1)).chunk(2, dim=-1)
        local_center = self.y_center_local[basin_ind, None, None]
        local_scale = self.y_scale_local[basin_ind, None, None].clamp_min(
            0.05 * self.y_scale_global.clamp_min(1e-8)
        )
        return local_center + local_scale * (center_shift + y_hat * log_scale.tanh().exp())


def attach_hydro_anchor(model, cfg, statistics, component="both"):
    """Replace either Adaptive normalization layer or both for ablation."""
    if component in ("both", "input"):
        model.adaptive_norm_input_layer = HydroAnchorInputs(cfg, statistics)
    if component in ("both", "output"):
        model.adaptive_reverse_norm_output_layer = HydroAnchorOutputs(cfg, statistics)
    return model
