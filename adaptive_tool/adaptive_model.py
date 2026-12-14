import torch
from neuralhydrology.nh_run import Config, eval_run, finetune
from neuralhydrology.training.train import BaseTrainer
import torch.nn as nn
from neuralhydrology.modelzoo import *
import time
from neuralhydrology.modelzoo.inputlayer import InputLayer, FC
from neuralhydrology.modelzoo.cudalstm import BaseModel, get_head
from neuralhydrology.evaluation.tester import LOGGER


class MLP(nn.Module):
    def __init__(self, n_in, n_out, n_hs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hs),
            nn.LeakyReLU(),
            nn.Linear(n_hs, n_out),
        )

    def forward(self, x):
        return self.net(x)


class AdaptiveNormInputs(nn.Module):
    def __init__(self, cfg: Config, dataset_local_info, global_args):
        super().__init__()
        self.global_args = global_args
        self.cfg = cfg
        if self.global_args.x_normalize_type in ['adaptive', 'local']:
            self.x_d_center_local = nn.Parameter(dataset_local_info['x_d_center_local'], requires_grad=False)
            self.x_d_scale_local = nn.Parameter(dataset_local_info['x_d_scale_local'], requires_grad=False)
        self.x_d_center_global = nn.Parameter(dataset_local_info['x_d_center_global'], requires_grad=False)
        self.x_d_scale_global = nn.Parameter(dataset_local_info['x_d_scale_global'], requires_grad=False)
        
        # self.x_d_center_weight_map = MLP(
        #     len(self.cfg.dynamic_inputs) + len(self.cfg.static_attributes),
        #     self.pre_basin_num,
        #     self.cfg.hidden_size * 2
        # )
        # self.x_d_scale_weight_map = MLP(
        #     len(self.cfg.dynamic_inputs) + len(self.cfg.static_attributes),
        #     self.pre_basin_num,
        #     self.cfg.hidden_size * 2
        # )
        if self.global_args.x_normalize_type == 'adaptive':
            self.pre_basin_num = self.x_d_center_local.shape[0]
            self.x_d_center_weight_map = nn.Linear(
                len(self.cfg.dynamic_inputs) + len(self.cfg.static_attributes),
                self.pre_basin_num,
        
            )
            self.x_d_scale_weight_map = nn.Linear(
                len(self.cfg.dynamic_inputs) + len(self.cfg.static_attributes),
                self.pre_basin_num,
            )
    
    def forward(self, basin_ind, x_d_un_norm, x_s_global_norm):
        if self.global_args.x_normalize_type == 'global':
            x_d_global_norm = (x_d_un_norm - self.x_d_center_global) / (self.x_d_scale_global + 1e-8)  # [bs, seq, n_x_d]
            return x_d_global_norm, 0
        
        elif self.global_args.x_normalize_type == 'local':
            now_batch_center = self.x_d_center_local[basin_ind]  # [bs, n_x_d]
            now_batch_scale = self.x_d_scale_local[basin_ind]  # [bs, n_x_d]
            x_d_local_norm = (x_d_un_norm - now_batch_center.unsqueeze(1)) / (now_batch_scale.unsqueeze(1) + 1e-8)
            return x_d_local_norm, 0
        
        elif self.global_args.x_normalize_type == 'adaptive':
            """adaptive to time-stap"""
            x_d_global_norm = (x_d_un_norm - self.x_d_center_global) / (self.x_d_scale_global + 1e-8)  # [bs, seq, n_x_d]
            bs, seq_len, _ = x_d_global_norm.shape
            
            x = torch.cat([x_d_global_norm, x_s_global_norm.unsqueeze(1).repeat(1, seq_len, 1)], dim=-1)  # [bs, seq, n_x_d + n_x_s]

            adaptive_real_start_time = time.time()
            
            x_d_center_weight = self.x_d_center_weight_map(x)
            x_d_center_score = nn.functional.softmax(x_d_center_weight, dim=-1)
            x_d_scale_weight = self.x_d_scale_weight_map(x)
            x_d_scale_score = nn.functional.softmax(x_d_scale_weight, dim=-1)

            now_batch_x_d_adaptive_center = x_d_center_score @ self.x_d_center_local
            now_batch_x_d_adaptive_scale = x_d_scale_score @ self.x_d_scale_local
            adaptive_real_end_time = time.time()
            adaptive_real_cost_time = adaptive_real_end_time - adaptive_real_start_time
            torch.clip_(now_batch_x_d_adaptive_scale, min=0)
            x_d_adaptive_norm = (x_d_un_norm - now_batch_x_d_adaptive_center) / (now_batch_x_d_adaptive_scale + 1e-8)
            return x_d_adaptive_norm, adaptive_real_cost_time
        else:
            raise RuntimeError(f'bad x_normalize_type: {self.global_args.x_normalize_type}')
    

class AdaptiveReverseNormOutpus(nn.Module):
    def __init__(self, cfg: Config, dataset_local_info, global_args):
        super().__init__()
        self.global_args = global_args
        self.cfg = cfg
        if self.global_args.x_normalize_type in ['adaptive', 'local']:
            self.y_center_local = nn.Parameter(dataset_local_info['y_center_local'], requires_grad=False)
            self.y_scale_local = nn.Parameter(dataset_local_info['y_scale_local'], requires_grad=False)
        self.y_center_global = nn.Parameter(dataset_local_info['y_center_global'], requires_grad=False)
        self.y_scale_global = nn.Parameter(dataset_local_info['y_scale_global'], requires_grad=False)

        # self.y_hat_center_weight_map = MLP(
        #     self.cfg.hidden_size + len(self.cfg.static_attributes),
        #     self.pre_basin_num,
        #     self.cfg.hidden_size * 2
        # )
        # self.y_hat_scale_weight_map = MLP(
        #     self.cfg.hidden_size + len(self.cfg.static_attributes),
        #     self.pre_basin_num,
        #     self.cfg.hidden_size * 2
        # )
        if self.global_args.x_normalize_type == 'adaptive':
            self.pre_basin_num = self.y_center_local.shape[0]
            self.y_hat_center_weight_map = nn.Linear(
                self.cfg.hidden_size + len(self.cfg.static_attributes),
                self.pre_basin_num,
            )
            self.y_hat_scale_weight_map = nn.Linear(
                self.cfg.hidden_size + len(self.cfg.static_attributes),
                self.pre_basin_num,
            )
    
    def forward(self, basin_ind, y_hat, hs_output, x_s_global_norm):
        """adaptive to time-stap"""
        if self.global_args.y_normalize_type == 'global':
            y_hat_global_reverse_norm = y_hat * (self.y_scale_global + 1e-8) + self.y_center_global
            return y_hat_global_reverse_norm
        
        elif self.global_args.y_normalize_type == 'local':
            now_batch_center = self.y_center_local[basin_ind]  # [bs, ]
            now_batch_scale = self.y_scale_local[basin_ind]  # [bs, ]
            y_hat_local_reverse_norm = y_hat * (now_batch_scale[:, None, None] + 1e-8) + now_batch_center[:, None, None]
            return y_hat_local_reverse_norm
        
        elif self.global_args.y_normalize_type == 'adaptive':

            bs, seq_len, _ = hs_output.shape
            last_state = torch.cat([hs_output, x_s_global_norm.unsqueeze(1).repeat(1, seq_len, 1)], dim=-1)  # [bs, seq, hs + n_static]
            y_hat_center_weight = self.y_hat_center_weight_map(last_state)
            y_hat_center_score = nn.functional.softmax(y_hat_center_weight, dim=-1)

            y_hat_scale_weight = self.y_hat_scale_weight_map(last_state)
            y_hat_scale_score = nn.functional.softmax(y_hat_scale_weight, dim=-1)
            
            now_batch_y_hat_adaptive_center = y_hat_center_score @ self.y_center_local
            now_batch_y_hat_adaptive_scale = y_hat_scale_score @ self.y_scale_local
            torch.clip_(now_batch_y_hat_adaptive_scale, min=0)
            y_hat_adaptive_reverse_norm = y_hat * (now_batch_y_hat_adaptive_scale[:, :, None] + 1e-8) + now_batch_y_hat_adaptive_center[:, :, None]
            return y_hat_adaptive_reverse_norm
        else:
            raise RuntimeError(f'bad y_normalize_type: {self.global_args.y_normalize_type}')


class SelfCudaLSTM(BaseModel):

    # specify submodules of the model that can later be used for finetuning. Names must match class attributes
    module_parts = ['embedding_net', 'lstm', 'head']

    def __init__(self, cfg: Config, dataset_local_info: dict, global_args):
        super().__init__(cfg=cfg)
        self.global_args = global_args
        self.adaptive_norm_input_layer = AdaptiveNormInputs(cfg, dataset_local_info, global_args)
        self.adaptive_reverse_norm_output_layer = AdaptiveReverseNormOutpus(cfg, dataset_local_info, global_args)

        self.embedding_net = InputLayer(cfg)

        self.lstm = nn.LSTM(input_size=self.embedding_net.output_size, hidden_size=cfg.hidden_size)

        self.dropout = nn.Dropout(p=cfg.output_dropout)

        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)

        self._reset_parameters()
        self.time_record = []

    def _reset_parameters(self):
        """Special initialization of certain model weights."""
        if self.cfg.initial_forget_bias is not None:
            self.lstm.bias_hh_l0.data[self.cfg.hidden_size:2 * self.cfg.hidden_size] = self.cfg.initial_forget_bias

    def forward(self, data):
        """Perform a forward pass on the CudaLSTM model.

        Parameters
        ----------
        data : Dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs.

        Returns
        -------
        Dict[str, torch.Tensor]
            Model outputs and intermediate states as a dictionary.
                - `y_hat`: model predictions of shape [batch size, sequence length, number of target variables].
                - `h_n`: hidden state at the last time step of the sequence of shape [batch size, 1, hidden size].
                - `c_n`: cell state at the last time step of the sequence of shape [batch size, 1, hidden size].
        """
        # possibly pass dynamic and static inputs through embedding layers, then concatenate them
        import numpy as np
        # torch.cuda.synchronize()
        # torch.cuda.empty_cache()
        # torch.cuda.reset_peak_memory_stats("cuda:0")
        total_start_time = time.time()

        data['x_d'], adaptive_input_real_cost = self.adaptive_norm_input_layer(basin_ind=data['basin_ind'], x_d_un_norm=data['x_d'], x_s_global_norm=data['x_s'])

        x_d = self.embedding_net(data)
        lstm_output, (h_n, c_n) = self.lstm(input=x_d)

        # reshape to [batch_size, seq, n_hiddens]
        lstm_output = lstm_output.transpose(0, 1)
        h_n = h_n.transpose(0, 1)
        c_n = c_n.transpose(0, 1)

        pred = {'lstm_output': lstm_output, 'h_n': h_n, 'c_n': c_n}
        pred.update(self.head(self.dropout(lstm_output)))

        pred['y_hat'] = self.adaptive_reverse_norm_output_layer(data['basin_ind'], pred['y_hat'], lstm_output, x_s_global_norm=data['x_s'])
        total_end_time = time.time()
        total_cost = (total_end_time - total_start_time)
        other = total_cost - adaptive_input_real_cost

        # torch.cuda.synchronize()
        # peak_mem_mb = torch.cuda.max_memory_allocated("cuda:0") / 1024**2
        # LOGGER.info(f"Peak inference memory: {peak_mem_mb:.2f} MB")
        self.time_record.append(total_cost)
        if len(self.time_record) == 110:
            LOGGER.info(f"Mean total: {np.mean(self.time_record[10:110])}, Std total: {np.std(self.time_record[10:110])}")
        # LOGGER.info(f"adaptive_input_real_cost: {adaptive_input_real_cost}, total: {total_cost}, other: {other}, rate: {adaptive_input_real_cost/ other:.2%}")
        return pred


try:
    from mamba_ssm import Mamba as Mamba_SSM
except ModuleNotFoundError:
    Mamba_SSM = None

class SelfMamba(BaseModel):
  
    # specify submodules of the model that can later be used for finetuning. Names must match class attributes
    module_parts = ['embedding_net', 'transition_layer', 'mamba', 'head']

    def __init__(self, cfg: Config, dataset_local_info: dict, global_args):
        super().__init__(cfg=cfg)

        self.global_args = global_args
        self.adaptive_norm_input_layer = AdaptiveNormInputs(cfg, dataset_local_info, global_args)
        self.adaptive_reverse_norm_output_layer = AdaptiveReverseNormOutpus(cfg, dataset_local_info, global_args)

        self.embedding_net = InputLayer(cfg)

        # using a linear layer to move from the emdedded_layer dims to the specified hidden size
        self.transition_layer = nn.Linear(self.embedding_net.output_size, self.cfg.hidden_size)

        if Mamba_SSM is None:
            raise ModuleNotFoundError(
                f"mamba_ssm, and dependencies, required. Please run: pip install mamba_ssm causal-conv1d>=1.1.0"
            )
        else:
            self.mamba = Mamba_SSM(
                d_model=self.cfg.hidden_size,
                d_state=self.cfg.mamba_d_state,
                d_conv=self.cfg.mamba_d_conv,
                expand=self.cfg.mamba_expand,
            )

        self.dropout = nn.Dropout(p=cfg.output_dropout)

        self.head = get_head(cfg=cfg, n_in=cfg.hidden_size, n_out=self.output_size)

    def forward(self, data):
        """Perform a forward pass on the CudaLSTM model.

        Parameters
        ----------
        data : Dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs.

        Returns
        -------
        Dict[str, torch.Tensor]
            Model outputs and intermediate states as a dictionary.
                - `y_hat`: model predictions of shape [batch size, sequence length, number of target variables].
                - `h_n`: hidden state at the last time step of the sequence of shape [batch size, 1, hidden size].
                - `c_n`: cell state at the last time step of the sequence of shape [batch size, 1, hidden size].
        """
        # possibly pass dynamic and static inputs through embedding layers, then concatenate them
        data['x_d'] = self.adaptive_norm_input_layer(basin_ind=data['basin_ind'], x_d_un_norm=data['x_d'], x_s_global_norm=data['x_s'])
        x_d = self.embedding_net(data)

        # reshaping dimensions to what mamba expects:
        x_d_transition = self.transition_layer(x_d)

        mamba_output = self.mamba(x_d_transition)

        # reshape to [batch_size, seq, n_hiddens]
        mamba_output = mamba_output.transpose(0, 1)

        pred = {'mamba_output': mamba_output}
        pred.update(self.head(self.dropout(mamba_output)))
        pred['y_hat'] = self.adaptive_reverse_norm_output_layer(data['basin_ind'], pred['y_hat'], mamba_output, x_s_global_norm=data['x_s'])
        return pred


import math
from neuralhydrology.modelzoo.transformer import _PositionalEncoding

class SelfTransformer(BaseModel):

    # specify submodules of the model that can later be used for finetuning. Names must match class attributes
    module_parts = ['embedding_net', 'encoder', 'head']

    def __init__(self, cfg: Config, dataset_local_info: dict, global_args):
        super().__init__(cfg=cfg)
        self.global_args = global_args
        self.adaptive_norm_input_layer = AdaptiveNormInputs(cfg, dataset_local_info, global_args)
        self.adaptive_reverse_norm_output_layer = AdaptiveReverseNormOutpus(cfg, dataset_local_info, global_args)

        # embedding net before transformer
        self.embedding_net = InputLayer(cfg)

        # ensure that the number of inputs into the self-attention layer is divisible by the number of heads
        if self.embedding_net.output_size % cfg.transformer_nheads != 0:
            raise ValueError("Embedding dimension must be divisible by number of transformer heads. "
                             "Use statics_embedding/dynamics_embedding and embedding_hiddens to specify the embedding.")

        self._sqrt_embedding_dim = math.sqrt(self.embedding_net.output_size)

        # positional encoder
        self._positional_encoding_type = cfg.transformer_positional_encoding_type
        if self._positional_encoding_type.lower() == 'concatenate':
            encoder_dim = self.embedding_net.output_size * 2
        elif self._positional_encoding_type.lower() == 'sum':
            encoder_dim = self.embedding_net.output_size
        else:
            raise RuntimeError(f"Unrecognized positional encoding type: {self._positional_encoding_type}")
        self.positional_encoder = _PositionalEncoding(embedding_dim=self.embedding_net.output_size,
                                                      dropout=cfg.transformer_positional_dropout,
                                                      position_type=cfg.transformer_positional_encoding_type,
                                                      max_len=cfg.seq_length)

        # positional mask
        self._mask = None

        # encoder
        encoder_layers = nn.TransformerEncoderLayer(d_model=encoder_dim,
                                                    nhead=cfg.transformer_nheads,
                                                    dim_feedforward=cfg.transformer_dim_feedforward,
                                                    dropout=cfg.transformer_dropout)
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layers,
                                             num_layers=cfg.transformer_nlayers,
                                             norm=None)

        # head (instead of a decoder)
        self.dropout = nn.Dropout(p=cfg.output_dropout)
        self.transition_layer = nn.Linear(self.embedding_net.output_size, self.cfg.hidden_size)
        self.head = get_head(cfg=cfg, n_in=self.cfg.hidden_size, n_out=self.output_size)

        # init weights and biases
        self._reset_parameters()

    def _reset_parameters(self):
        # this initialization strategy was tested empirically but may not be the universally best strategy in all cases.
        initrange = 0.1
        for layer in self.encoder.layers:
            layer.linear1.weight.data.uniform_(-initrange, initrange)
            layer.linear1.bias.data.zero_()
            layer.linear2.weight.data.uniform_(-initrange, initrange)
            layer.linear2.bias.data.zero_()

    def forward(self, data):
        """Perform a forward pass on the CudaLSTM model.

        Parameters
        ----------
        data : Dict[str, torch.Tensor]
            Dictionary, containing input features as key-value pairs.

        Returns
        -------
        Dict[str, torch.Tensor]
            Model outputs and intermediate states as a dictionary.
                - `y_hat`: model predictions of shape [batch size, sequence length, number of target variables].
                - `h_n`: hidden state at the last time step of the sequence of shape [batch size, 1, hidden size].
                - `c_n`: cell state at the last time step of the sequence of shape [batch size, 1, hidden size].
        """
        # possibly pass dynamic and static inputs through embedding layers, then concatenate them
        # torch.cuda.synchronize()
        # torch.cuda.empty_cache()
        # torch.cuda.reset_peak_memory_stats("cuda:0")
        total_start_time = time.time()
        data['x_d'], adaptive_input_real_cost = self.adaptive_norm_input_layer(basin_ind=data['basin_ind'], x_d_un_norm=data['x_d'], x_s_global_norm=data['x_s'])

        # pass dynamic and static inputs through embedding layers, then concatenate them
        x_d = self.embedding_net(data)

        positional_encoding = self.positional_encoder(x_d * self._sqrt_embedding_dim)

        # mask out future values
        if self._mask is None or self._mask.size(0) != len(x_d):
            self._mask = torch.triu(x_d.new_full((len(x_d), len(x_d)), fill_value=float('-inf')), diagonal=1)

        # encoding
        output = self.encoder(positional_encoding, self._mask)
        output = output.transpose(0, 1)
        output = self.transition_layer(output)
        # head
        pred = self.head(self.dropout(output))

        # add embedding and positional encoding to output
        pred['embedding'] = x_d
        pred['positional_encoding'] = positional_encoding

        pred['y_hat'] = self.adaptive_reverse_norm_output_layer(data['basin_ind'], pred['y_hat'], output, x_s_global_norm=data['x_s'])

        # torch.cuda.synchronize()
        # peak_mem_mb = torch.cuda.max_memory_allocated("cuda:0") / 1024**2
        # LOGGER.info(f"Peak inference memory: {peak_mem_mb:.2f} MB")

        total_end_time = time.time()
        total_cost = (total_end_time - total_start_time)
        other = total_cost - adaptive_input_real_cost
        # LOGGER.info(f"adaptive_input_real_cost: {adaptive_input_real_cost}, total: {total_cost}, other: {other}, rate: {adaptive_input_real_cost/ other:.2%}")
        return pred
