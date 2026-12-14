from pathlib import Path

import pandas as pd
import torch
from neuralhydrology.nh_run import Config, eval_run, finetune
from neuralhydrology.training.train import BaseTrainer
import torch.nn as nn
from neuralhydrology.modelzoo import *
from neuralhydrology.datasetzoo import *
from neuralhydrology.evaluation import *
from neuralhydrology.modelzoo.inputlayer import InputLayer, FC
from neuralhydrology.modelzoo.cudalstm import BaseModel, get_head
from functools import partial
from adaptive_tool.adaptive_dataset import get_adaptive_dataset_class
from adaptive_tool.adaptive_model import SelfCudaLSTM, SelfMamba, SelfTransformer


def get_model(cfg: Config, dataset_local_info: dict) -> nn.Module:
    """Get model object, depending on the run configuration.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    Returns
    -------
    nn.Module
        A new model instance of the type specified in the config.
    """
    if cfg.model.lower() in SINGLE_FREQ_MODELS and len(cfg.use_frequencies) > 1:
        raise ValueError(f"Model {cfg.model} does not support multiple frequencies.")

    if cfg.model.lower() not in AUTOREGRESSIVE_MODELS and cfg.autoregressive_inputs:
        raise ValueError(f"Model {cfg.model} does not support autoregression.")

    if cfg.model.lower() != "mclstm" and cfg.mass_inputs:
        raise ValueError(f"The use of 'mass_inputs' with {cfg.model} is not supported.")

    if cfg.model.lower() == "arlstm":
        model = ARLSTM(cfg=cfg)
    elif cfg.model.lower() == "cudalstm":
        model = CudaLSTM(cfg=cfg)
    elif cfg.model.lower() == "self_cudalstm":
        model = SelfCudaLSTM(cfg=cfg, dataset_local_info=dataset_local_info, global_args=GLOBAL_ARGS)
    elif cfg.model.lower() == "ealstm":
        model = EALSTM(cfg=cfg)
    elif cfg.model.lower() == "customlstm":
        model = CustomLSTM(cfg=cfg)
    elif cfg.model.lower() == "lstm":
        warnings.warn(
            "The `LSTM` class has been renamed to `CustomLSTM`. Support for `LSTM` will we dropped in the future.",
            FutureWarning)
        model = CustomLSTM(cfg=cfg)
    elif cfg.model.lower() == "gru":
        model = GRU(cfg=cfg)
    elif cfg.model.lower() == "embcudalstm":
        model = EmbCudaLSTM(cfg=cfg)
    elif cfg.model.lower() == "mtslstm":
        model = MTSLSTM(cfg=cfg)
    elif cfg.model.lower() == "odelstm":
        model = ODELSTM(cfg=cfg)
    elif cfg.model.lower() == "mclstm":
        model = MCLSTM(cfg=cfg)
    elif cfg.model.lower() == "transformer":
        model = Transformer(cfg=cfg)
    elif cfg.model.lower() == "self_transformer":
        model = SelfTransformer(cfg=cfg, dataset_local_info=dataset_local_info, global_args=GLOBAL_ARGS)

    elif cfg.model.lower() == "mamba":
        model = Mamba(cfg=cfg)
    elif cfg.model.lower() == "self_mamba":
        model = SelfMamba(cfg=cfg, dataset_local_info=dataset_local_info, global_args=GLOBAL_ARGS)

    elif cfg.model.lower() == "handoff_forecast_lstm":
        model = HandoffForecastLSTM(cfg=cfg)
    elif cfg.model.lower() == "multihead_forecast_lstm":
        model = MultiHeadForecastLSTM(cfg=cfg)
    elif cfg.model.lower() == "sequential_forecast_lstm":
        model = SequentialForecastLSTM(cfg=cfg)
    elif cfg.model.lower() == "stacked_forecast_lstm":
        model = StackedForecastLSTM(cfg=cfg)
    elif cfg.model.lower() == "hybrid_model":
        model = HybridModel(cfg=cfg)
    else:
        raise NotImplementedError(f"{cfg.model} not implemented or not linked in `get_model()`")

    return model


def get_dataset(cfg: Config,
                is_train: bool,
                period: str,
                basin: str = None,
                additional_features: list = [],
                id_to_int: dict = {},
                scaler: dict = {}) -> BaseDataset:

    Dataset = get_adaptive_dataset_class(cfg)
    
    ds = Dataset(cfg=cfg,
                 is_train=is_train,
                 period=period,
                 basin=basin,
                 additional_features=additional_features,
                 id_to_int=id_to_int,
                 scaler=scaler)
    return ds


from neuralhydrology.evaluation.tester import (
    NoEvaluationDataError, DataLoader, sort_frequencies, get_frequency_factor, get_available_metrics,
    calculate_metrics, AllNaNError, LOGGER
)
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import xarray
import random
import sys


class SelfRegressionTester(RegressionTester):
    def __init__(self, *args, **kwargs):
        super(SelfRegressionTester, self).__init__(*args, **kwargs)

    def _get_dataset(self, basin: str) -> BaseDataset:
        """Get dataset for a single basin."""
        ds = get_dataset(cfg=self.cfg,
                         is_train=False,
                         period=self.period,
                         basin=basin,
                         additional_features=self.additional_features,
                         id_to_int=self.id_to_int,
                         scaler=self.scaler)
        return ds

    def evaluate(self,
                 epoch: int = None,
                 save_results: bool = True,
                 save_all_output: bool = False,
                 metrics = [],
                 model: torch.nn.Module = None,
                 experiment_logger = None) -> dict:
        if model is None:
            if self.init_model:
                self._load_weights(epoch=epoch)
                model = self.model
            else:
                raise RuntimeError("No model was initialized for the evaluation")

        # during validation, depending on settings, only evaluate on a random subset of basins
        basins = self.basins
        if self.period == "validation":
            if len(basins) > self.cfg.validate_n_random_basins:
                random.shuffle(basins)
                basins = basins[:self.cfg.validate_n_random_basins]

        # force model to train-mode when doing mc-dropout evaluation
        if self.cfg.mc_dropout:
            model.train()
        else:
            model.eval()

        results = defaultdict(dict)
        all_output = {basin: None for basin in basins}

        pbar = tqdm(basins, file=sys.stdout, disable=self._disable_pbar)
        pbar.set_description('# Validation' if self.period == "validation" else "# Evaluation")

        for basin in pbar:

            if self.cfg.cache_validation_data and basin in self.cached_datasets.keys():
                ds = self.cached_datasets[basin]
            else:
                try:
                    ds = self._get_dataset(basin)
                except NoEvaluationDataError as error:
                    # skip basin
                    continue
                if self.cfg.cache_validation_data and self.period == "validation":
                    self.cached_datasets[basin] = ds

            loader = DataLoader(ds, batch_size=self.cfg.batch_size, num_workers=0, collate_fn=ds.collate_fn)

            y_hat, y, dates, all_losses, all_output[basin] = self._evaluate(model, loader, ds.frequencies,
                                                                            save_all_output)

            # log loss of this basin plus number of samples in the logger to compute epoch aggregates later
            if experiment_logger is not None:
                experiment_logger.log_step(**{k: (v, len(loader)) for k, v in all_losses.items()})

            predict_last_n = self.cfg.predict_last_n
            seq_length = self.cfg.seq_length
            # if predict_last_n/seq_length are int, there's only one frequency
            if isinstance(predict_last_n, int):
                predict_last_n = {ds.frequencies[0]: predict_last_n}
            if isinstance(seq_length, int):
                seq_length = {ds.frequencies[0]: seq_length}
            lowest_freq = sort_frequencies(ds.frequencies)[0]
            for freq in ds.frequencies:
                if predict_last_n[freq] == 0:
                    continue  # this frequency is not being predicted
                results[basin][freq] = {}

                # rescale observations

                # feature_scaler = self.scaler["xarray_feature_scale"][self.cfg.target_variables].to_array().values
                # feature_center = self.scaler["xarray_feature_center"][self.cfg.target_variables].to_array().values

                # if ds.y_normalize_type == 'global':
                #     feature_scaler = np.array([ds.y_scale_global + 1e-8], dtype=np.float32)
                #     feature_center = np.array([ds.y_center_global], dtype=np.float32)
                # else:
                #     feature_scaler = np.array([ds.y_scale_local_record[basin] + 1e-8], dtype=np.float32)
                #     feature_center = np.array([ds.y_center_local_record[basin]], dtype=np.float32)
                feature_scaler = np.array([1.0], dtype=np.float32)
                feature_center = np.array([0.0], dtype=np.float32)

                y_freq = y[freq] * feature_scaler + feature_center
                # rescale predictions
                if y_hat[freq].ndim == 3 or (len(feature_scaler) == 1):
                    y_hat_freq = y_hat[freq] * feature_scaler + feature_center
                elif y_hat[freq].ndim == 4:
                    # if y_hat has 4 dim and we have multiple features we expand the dimensions for scaling
                    feature_scaler = np.expand_dims(feature_scaler, (0, 1, 3))
                    feature_center = np.expand_dims(feature_center, (0, 1, 3))
                    y_hat_freq = y_hat[freq] * feature_scaler + feature_center
                else:
                    raise RuntimeError(f"Simulations have {y_hat[freq].ndim} dimension. Only 3 and 4 are supported.")

                # Create data_vars dictionary for the xarray.Dataset
                data_vars = self._create_xarray_data_vars(y_hat_freq, y_freq)

                # freq_range are the steps of the current frequency at each lowest-frequency step
                frequency_factor = int(get_frequency_factor(lowest_freq, freq))

                # Create coords dictionary for the xarray.Dataset. 'date' can be directly infered from the dates
                # dictionary. We index the sample by the date of the last timestep of the sequence. The 'time_step'
                # index that specifies the position in the output sequence (relative to the end) can be inferred by
                # computing the timedelta of the dates. To account for predict_last_n > 1 and multi-freq stuff, we
                # need to add the frequency factor and remove 1 (to start at zero).
                coords = {
                    'date':
                        dates[lowest_freq][:, -1],
                    'time_step': ((dates[freq][0, :] - dates[freq][0, -1]) / pd.Timedelta(freq)).astype(np.int64) +
                                 frequency_factor - 1
                }
                xr = xarray.Dataset(data_vars=data_vars, coords=coords)
                xr = xr.reindex({
                    'date':
                        pd.DatetimeIndex(pd.date_range(xr["date"].values[0], xr["date"].values[-1], freq=lowest_freq),
                                         name='date')
                })
                results[basin][freq]['xr'] = xr

                # create datetime range at the current frequency
                freq_date_range = pd.date_range(start=dates[lowest_freq][0, -1], end=dates[freq][-1, -1], freq=freq)
                # remove datetime steps that are not being predicted from the datetime range
                mask = np.ones(frequency_factor).astype(bool)
                mask[:-predict_last_n[freq]] = False
                freq_date_range = freq_date_range[np.tile(mask, len(xr['date']))]

                # only warn once per freq
                if frequency_factor < predict_last_n[freq] and basin == basins[0]:
                    tqdm.write(f'Metrics for {freq} are calculated over last {frequency_factor} elements only. '
                               f'Ignoring {predict_last_n[freq] - frequency_factor} predictions per sequence.')

                if metrics:
                    for target_variable in self.cfg.target_variables:
                        # stack dates and time_steps so we don't just evaluate every 24H when use_frequencies=[1D, 1H]
                        obs = xr.isel(time_step=slice(-frequency_factor, None)) \
                            .stack(datetime=['date', 'time_step']) \
                            .drop_vars({'datetime', 'date', 'time_step'})[f"{target_variable}_obs"]
                        obs['datetime'] = freq_date_range
                        # check if there are observations for this period
                        if not all(obs.isnull()):
                            sim = xr.isel(time_step=slice(-frequency_factor, None)) \
                                .stack(datetime=['date', 'time_step']) \
                                .drop_vars({'datetime', 'date', 'time_step'})[f"{target_variable}_sim"]
                            sim['datetime'] = freq_date_range

                            # clip negative predictions to zero, if variable is listed in config 'clip_target_to_zero'
                            if target_variable in self.cfg.clip_targets_to_zero:
                                sim = xarray.where(sim < 0, 0, sim)

                            if 'samples' in sim.dims:
                                sim = sim.mean(dim='samples')

                            var_metrics = metrics if isinstance(metrics, list) else metrics[target_variable]
                            if 'all' in var_metrics:
                                var_metrics = get_available_metrics()
                            try:
                                values = calculate_metrics(obs, sim, metrics=var_metrics, resolution=freq)
                            except AllNaNError as err:
                                msg = f'Basin {basin} ' \
                                    + (f'{target_variable} ' if len(self.cfg.target_variables) > 1 else '') \
                                    + (f'{freq} ' if len(ds.frequencies) > 1 else '') \
                                    + str(err)
                                LOGGER.warning(msg)
                                values = {metric: np.nan for metric in var_metrics}

                            # add variable identifier to metrics if needed
                            if len(self.cfg.target_variables) > 1:
                                values = {f"{target_variable}_{key}": val for key, val in values.items()}
                            # add frequency identifier to metrics if needed
                            if len(ds.frequencies) > 1:
                                values = {f"{key}_{freq}": val for key, val in values.items()}
                            if experiment_logger is not None:
                                experiment_logger.log_step(**values)
                            for k, v in values.items():
                                results[basin][freq][k] = v

        # convert default dict back to normal Python dict to avoid unexpected behavior when trying to access
        # a non-existing basin
        results = dict(results)

        if (self.period == "validation") and (self.cfg.log_n_figures > 0) and (experiment_logger
                                                                               is not None) and results:
            self._create_and_log_figures(results, experiment_logger, epoch)

        # save model output to file, if requested
        results_to_save = None
        states_to_save = None
        if save_results:
            results_to_save = results
        if save_all_output:
            states_to_save = all_output
        if save_results or save_all_output:
            self._save_results(results=results_to_save, states=states_to_save, epoch=epoch)

        return results


def get_tester(cfg: Config, run_dir: Path, period: str, init_model: bool) -> BaseTester:
    """Get specific tester class objects depending on the model (head) type.

    Parameters
    ----------
    cfg : Config
        The run configuration.
    run_dir : Path
        Path to the run directory.
    period : {'train', 'validation', 'test'}
        The period to evaluate.
    init_model : bool
        If True, the model weights will be initialized with the checkpoint from the last available epoch in `run_dir`.

    Returns
    -------
    BaseTester
        `RegressionTester` if the model head is 'regression'. `UncertaintyTester` if the model head is one of
        {'gmm', 'cmal', 'umal'} or if the evaluation is run in MC-Dropout mode.
    """
    if cfg.mc_dropout or cfg.head.lower() in ["gmm", "cmal", "umal"]:
        Tester = UncertaintyTester
    # MC-LSTM is a special case, where the head returns an empty string but the model is trained as regression model.
    elif cfg.head.lower() in ["regression", ""]:
        Tester = SelfRegressionTester
    else:
        NotImplementedError(f"No evaluation method implemented for {cfg.head} head")

    return Tester(cfg=cfg, run_dir=run_dir, period=period, init_model=init_model)


from collections import OrderedDict

def tensor_bytes(x):
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    elif isinstance(x, (list, tuple)):
        return sum(tensor_bytes(i) for i in x)
    elif isinstance(x, dict):
        return sum(tensor_bytes(v) for v in x.values())
    return 0

def get_module_memory_profile(model, leaf_only=True):

    profile = OrderedDict()

    # 先记录每个模块的参数和buffer显存
    for name, module in model.named_modules():
        if name == "":
            name = "root"

        if leaf_only and len(list(module.children())) > 0:
            continue

        param_bytes = sum(p.numel() * p.element_size() for p in module.parameters(recurse=False))
        buffer_bytes = sum(b.numel() * b.element_size() for b in module.buffers(recurse=False))

        profile[name] = {
            "param_mb": param_bytes / 1024**2,
            "buffer_mb": buffer_bytes / 1024**2,
            "output_mb": 0.0,
            "total_visible_mb": 0.0,
        }

    handles = []

    # forward hook记录输出激活大小
    for name, module in model.named_modules():
        if name == "":
            name = "root"

        if leaf_only and len(list(module.children())) > 0:
            continue

        def make_hook(module_name):
            def hook(module, inputs, outputs):
                output_mb = tensor_bytes(outputs) / 1024**2
                profile[module_name]["output_mb"] = output_mb
                profile[module_name]["total_visible_mb"] = (
                    profile[module_name]["param_mb"]
                    + profile[module_name]["buffer_mb"]
                    + profile[module_name]["output_mb"]
                )
            return hook

        handles.append(module.register_forward_hook(make_hook(name)))

    return handles, profile


class SelfDefineTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _get_model(self) -> torch.nn.Module:
        
        return get_model(cfg=self.cfg, dataset_local_info=self.loader.dataset.local_info)

    def _get_dataset(self):
        return get_dataset(cfg=self.cfg, period="train", is_train=True, scaler=self._scaler)

    def _get_tester(self) -> BaseTester:
        return get_tester(cfg=self.cfg, run_dir=self.cfg.run_dir, period="validation", init_model=False)

def start_training(cfg: Config):
    """Start model training.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    """
    # MC-LSTM is a special case, where the head returns an empty string but the model is trained as regression model.
    if cfg.head.lower() in ['regression', 'gmm', 'umal', 'cmal', '']:
        print(f"\n>>> build trainer ...", flush=True)
        trainer = SelfDefineTrainer(cfg=cfg)
    else:
        raise ValueError(f"Unknown head {cfg.head}.")
    trainer.initialize_training()
    trainer.train_and_validate()

    # trainer.validator.evaluate(
    #     epoch=0,
    #     save_results=trainer.cfg.save_validation_results,
    #     save_all_output=trainer.cfg.save_all_output,
    #     metrics=trainer.cfg.metrics,
    #     model=trainer.model,
    #     experiment_logger=trainer.experiment_logger.valid()
    #     )
    
    


def start_run(config_file: Path, gpu: int = None):
    """Start training a model.

    Parameters
    ----------
    config_file : Path
        Path to a configuration file (.yml), defining the settings for the specific run.
    gpu : int, optional
        GPU id to use. Will override config argument 'device'. A value smaller than zero indicates CPU.

    """

    config = Config(config_file)

    # check if a GPU has been specified as command line argument. If yes, overwrite config
    if gpu is not None and gpu >= 0:
        config.device = f"cuda:{gpu}"
    if gpu is not None and gpu < 0:
        config.device = "cpu"

    start_training(config)


if __name__ == '__main__':
    import argparse
    import warnings
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_config', type=str)
    parser.add_argument('--x_normalize_type', type=str)
    parser.add_argument('--y_normalize_type', type=str)
    GLOBAL_ARGS = parser.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start_run(config_file=Path(GLOBAL_ARGS.exp_config))
    