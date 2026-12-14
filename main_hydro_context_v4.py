"""Train HydroContext v4 using the original adaptive training pipeline."""

import main_adaptive
from adaptive_tool.hydro_context_v4 import HydroContextV4
from main_hydro_context import ContextTester, main


class ContextV4Trainer(main_adaptive.SelfDefineTrainer):
    def _get_model(self):
        model = super()._get_model()
        if not main_adaptive.GLOBAL_ARGS.disable_context:
            print(f"\n>>> build HydroContextV4 ...", flush=True)
            model.embedding_net = HydroContextV4(
                model.embedding_net,
                num_forcings=len(self.cfg.dynamic_inputs),
                num_attributes=len(self.cfg.static_attributes),
            )
        return model

    def _get_tester(self):
        return ContextTester(self.cfg, self.cfg.run_dir, period="validation", init_model=False)


if __name__ == "__main__":
    main(trainer_class=ContextV4Trainer, method="hydrocontextv4")
