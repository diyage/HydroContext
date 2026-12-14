"""Train HydroContext with the existing adaptive training and validation pipeline."""

import argparse
import logging
from pathlib import Path
import random
import numpy as np

import main_adaptive
from adaptive_tool.hydro_context import HydroContext
from neuralhydrology.nh_run import Config


LOGGER = logging.getLogger(__name__)
PROJECT = Path(__file__).resolve().parent
LEGACY_PROJECT = PROJECT.parent / "fused_hydrology_data"


class ContextTester(main_adaptive.SelfRegressionTester):
    def evaluate(self, *args, **kwargs):
        results = super().evaluate(*args, **kwargs)
        scores = np.asarray([
            metrics.get("NSE", np.nan)
            for frequencies in results.values()
            for metrics in frequencies.values()
        ])
        retained = scores[scores >= 0]
        median = np.median(retained) if retained.size else np.nan
        LOGGER.info(
            "Epoch %s basin NSE median (NSE >= 0): %.8f | retained %d/%d | negative %d | NaN %d",
            kwargs.get("epoch"), median, retained.size, scores.size,
            (scores < 0).sum(), np.isnan(scores).sum(),
        )
        return results


class ContextTrainer(main_adaptive.SelfDefineTrainer):
    def _get_model(self):
        model = super()._get_model()
        if not main_adaptive.GLOBAL_ARGS.disable_context:
            model.adaptive_norm_input_layer = HydroContext(
                model.adaptive_norm_input_layer,
                num_forcings=len(self.cfg.dynamic_inputs),
                num_attributes=len(self.cfg.static_attributes),
            )
        return model

    def _get_tester(self):
        return ContextTester(self.cfg, self.cfg.run_dir, period="validation", init_model=False)


def main(trainer_class=ContextTrainer, method="hydrocontext"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_config", type=Path, required=True)
    parser.add_argument("--disable_context", action="store_true")
    args = parser.parse_args()
    args.x_normalize_type = "adaptive"
    args.y_normalize_type = "adaptive"
    main_adaptive.GLOBAL_ARGS = args

    cfg = Config(args.exp_config)
    if cfg.model.lower() not in {"self_cudalstm", "self_transformer"}:
        parser.error("Use an adaptive CUDA LSTM or Transformer configuration")
    name = f"{method}_off" if args.disable_context else method
    overrides = {
        "device": "cuda:0",
    }
    for field in ("train_basin_file", "validation_basin_file", "test_basin_file"):
        path = getattr(cfg, field)
        if path.is_relative_to(LEGACY_PROJECT) and not path.exists():
            overrides[field] = PROJECT / path.relative_to(LEGACY_PROJECT)
    
    cfg.update_config(overrides)

    trainer = trainer_class(cfg=cfg)
    trainer.initialize_training()
    trainer.train_and_validate()


if __name__ == "__main__":
    main()
