"""Retain the student checkpoint with the highest LIBERO validation success rate."""

import json
import logging
import math
from pathlib import Path

from fast_rua.trainer.best_checkpoint import preserve_best


METRIC = "val-aux/libero/success/macro_mean@1"
SUITE_METRICS = tuple(
    f"val-aux/{suite}/success/mean@1"
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
)
LOGGER = logging.getLogger(__name__)


class LiberoBestCheckpoint:
    def __init__(self, config):
        trainer = config.trainer
        if trainer.best_checkpoint.enable:
            raise ValueError("Select one best-checkpoint criterion for this run")
        if config.actor_rollout_ref.actor.checkpoint.get("async_save", False):
            raise ValueError("LIBERO validation best requires synchronous checkpoint saving")
        self.run_dir = Path(config.run_dir)
        self.root = Path(trainer.default_local_dir)
        self.tracker = self.root / "latest_checkpointed_iteration.txt"
        self.save_freq = trainer.save_freq
        self.test_freq = trainer.test_freq

    def needs_validation_checkpoint(self, step, last_step):
        validates = self.test_freq > 0 and (step >= last_step or step % self.test_freq == 0)
        saves = self.save_freq > 0 and (step >= last_step or step % self.save_freq == 0)
        return validates and not saves

    def latest_step(self):
        return int(self.tracker.read_text().strip()) if self.tracker.is_file() else None

    @staticmethod
    def score(metrics):
        if not all(key in metrics and math.isfinite(metrics[key]) for key in SUITE_METRICS):
            return None
        return math.fsum(metrics[key] for key in SUITE_METRICS) / len(SUITE_METRICS)

    def _preserve(self, step, score):
        preserve_best(
            self.run_dir, self.root, step, score, METRIC,
            score_semantics="Equal-weight mean success@1 over the four LIBERO validation suites",
        )

    def record_validation(self, step, metrics):
        score = self.score(metrics)
        if score is None:
            LOGGER.warning("LIBERO best checkpoint skipped at step %d: validation is missing a suite score", step)
            return
        metrics[METRIC] = score
        # Fresh step 0 has no checkpoint. A resumed step may already have weights saved.
        if self.latest_step() == step:
            self._preserve(step, score)

    def restore_from_metrics(self):
        """Bootstrap best from the saved weights of a run started before best tracking."""
        if (self.run_dir / "best_checkpoints" / "best.json").is_file():
            return
        latest = self.latest_step()
        if latest is None:
            return

        candidates = set()
        for path in self.root.glob("global_step_*"):
            suffix = path.name.removeprefix("global_step_")
            if suffix.isdecimal() and (path / "data.pt").is_file() and any((path / "actor").glob("model*.pt")):
                candidates.add(int(suffix))

        best = None
        for path in sorted(self.run_dir.glob("metrics_*.jsonl")):
            with path.open(encoding="utf-8") as log:
                for line in log:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A prior process may have stopped during a write.
                    step = record["step"]
                    if step > latest or step not in candidates:
                        continue
                    score = self.score(record["data"])
                    if score is not None and (best is None or (score, -step) > (best[0], -best[1])):
                        best = (score, step)
        if best is not None:
            score, step = best
            self._preserve(step, score)
