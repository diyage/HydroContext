"""Expose antecedent meteorology directly to the discharge regression head."""

import torch
from torch import nn
from torch.nn import functional as F

from adaptive_tool.adaptive_model import SelfCudaLSTM, SelfTransformer


class HydroContextV5(nn.Module):
    """Use the backbone state to read causal forcing history at the head."""

    lag_bands = ((0, 3), (3, 14), (14, 60))

    def __init__(self, head, hidden_size, num_forcings):
        super().__init__()
        self.head = head
        with torch.random.fork_rng(devices=[]):
            self.context = nn.Sequential(
                nn.Linear(hidden_size + len(self.lag_bands) * num_forcings, 32),
                nn.SiLU(),
                nn.Linear(32, hidden_size, bias=False),
            )
        nn.init.zeros_(self.context[-1].weight)

    def forward(self, hidden, forcing):
        steps = torch.arange(forcing.shape[1], device=forcing.device)
        prefix = F.pad(forcing.cumsum(dim=1), (0, 0, 1, 0))
        means = []
        for recent_lag, old_lag in self.lag_bands:
            stop = (steps - recent_lag).clamp_min(0)
            start = (steps - old_lag).clamp_min(0)
            count = (stop - start).clamp_min(1).view(1, -1, 1)
            means.append((prefix.index_select(1, stop) - prefix.index_select(1, start)) / count)
        residual = self.context(torch.cat((hidden, *means), dim=-1))
        residual = residual.tanh() * (steps > 0).view(1, -1, 1)
        return self.head(hidden + residual)


class ContextV5CudaLSTM(SelfCudaLSTM):
    def __init__(self, cfg, dataset_local_info, global_args):
        super().__init__(cfg, dataset_local_info, global_args)
        self.head = HydroContextV5(self.head, cfg.hidden_size, len(cfg.dynamic_inputs))

    def forward(self, data):
        forcing, _ = self.adaptive_norm_input_layer(data["basin_ind"], data["x_d"], data["x_s"])
        embedded = self.embedding_net({**data, "x_d": forcing})
        sequence, (hidden, cell) = self.lstm(embedded)
        sequence = sequence.transpose(0, 1)
        pred = self.head(self.dropout(sequence), forcing)
        pred.update(lstm_output=sequence, h_n=hidden.transpose(0, 1), c_n=cell.transpose(0, 1))
        pred["y_hat"] = self.adaptive_reverse_norm_output_layer(
            data["basin_ind"], pred["y_hat"], sequence, data["x_s"]
        )
        return pred


class ContextV5Transformer(SelfTransformer):
    def __init__(self, cfg, dataset_local_info, global_args):
        super().__init__(cfg, dataset_local_info, global_args)
        self.head = HydroContextV5(self.head, cfg.hidden_size, len(cfg.dynamic_inputs))

    def forward(self, data):
        forcing, _ = self.adaptive_norm_input_layer(data["basin_ind"], data["x_d"], data["x_s"])
        embedded = self.embedding_net({**data, "x_d": forcing})
        positions = self.positional_encoder(embedded * self._sqrt_embedding_dim)
        length = embedded.shape[0]
        if self._mask is None or self._mask.shape[0] != length or self._mask.device != embedded.device:
            self._mask = torch.triu(embedded.new_full((length, length), float("-inf")), diagonal=1)
        sequence = self.transition_layer(self.encoder(positions, self._mask).transpose(0, 1))
        pred = self.head(self.dropout(sequence), forcing)
        pred.update(embedding=embedded, positional_encoding=positions)
        pred["y_hat"] = self.adaptive_reverse_norm_output_layer(
            data["basin_ind"], pred["y_hat"], sequence, data["x_s"]
        )
        return pred
