"""Post-hoc BF16 held-out evaluation of a saved training checkpoint (zero training updates)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from .evidence import atomic_json, gather, world_size


class EvaluationComplete(Exception):
    """Raised once all held-out panels have been evaluated to stop before training."""


@contextmanager
def _overrides(runtime, stage, step, output):
    saved_step, saved_build, saved_evidence = runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence

    def checkpoint(directory, config=None):
        return step if Path(directory).resolve() == stage else saved_step(directory, config)

    def build(*args, **kwargs):
        cfg = saved_build(*args, **kwargs)
        cfg.checkpoint.save = None
        cfg.checkpoint.async_save = False
        return cfg

    class Evaluation(saved_evidence):
        def panels(self, at):
            return tuple(self.heldout["panels"])

        def on_data_init_start(self, context):
            super().on_data_init_start(context)
            stored = json.loads((stage / f"rank-{self.rank:04d}" / f"validation-{step:04d}.json").read_text())
            fresh = self.evaluations[str(step)]
            if [w["content_sha256"] for w in fresh["windows"]] != [w["content_sha256"] for w in stored["windows"]]:
                raise RuntimeError("validation windows differ from the stage's own")
            summary = {"stage": str(stage), "step": step,
                       "validation": {"mean_ce": fresh["mean_ce"], "stored_mean_ce": stored["mean_ce"],
                                      "offset": fresh["mean_ce"] - stored["mean_ce"]},
                       "heldout": {"manifest_sha256": self.heldout["manifest_sha256"],
                                   **{name: values[str(step)] for name, values in self.heldout_evaluations.items()}}}
            ranks = gather({"rank": self.rank, **summary})
            if self.rank == 0:
                atomic_json(output / "evaluation.json", {"passed": True, "training_updates": 0, **summary, "ranks": ranks})
            raise EvaluationComplete

    runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence = checkpoint, build, Evaluation
    try:
        yield
    finally:
        runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence = saved_step, saved_build, saved_evidence


def main(argv=None):
    from . import runtime
    from .heldout import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="completed training stage directory")
    parser.add_argument("--step", required=True, type=int, help="saved checkpoint step")
    parser.add_argument("--heldout-panels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    args = parser.parse_args(argv)
    stage, output = args.stage.resolve(), args.output.resolve()
    config = json.loads((stage / "complete.json").read_text())["config"]
    if int(os.environ.get("WORLD_SIZE", "0")) != world_size(config):
        parser.error("launch one torchrun rank per data-parallel rank of the stage")
    heldout = load(args.heldout_panels, config["model"])
    if int(os.environ["RANK"]) == 0:
        output.mkdir(parents=True)
        atomic_json(output / "source.json", {"stage": str(stage), "step": args.step,
                                             "heldout_manifest": heldout["manifest_path"]})
        atomic_json(output / "config.json", {**config, "heldout_panels": heldout["manifest_path"],
                                             "heldout_panels_sha256": heldout["manifest_sha256"]})
    while not (output / "config.json").is_file():
        time.sleep(.2)
    with _overrides(runtime, stage, args.step, output):
        try:
            runtime.main(["--config", str(output / "config.json"), "--run-dir", str(output / "run"),
                          "--phase", "train", "--resume-from", str(stage)])
        except EvaluationComplete:
            return
    raise RuntimeError("runtime returned without evaluating the restored checkpoint")


if __name__ == "__main__":
    main()
