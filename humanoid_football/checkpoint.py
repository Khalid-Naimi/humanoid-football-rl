"""Save the newest robot during training so the viewer can reload it live."""
import json
import os
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


def save_latest(model, folder):
    """Write model.zip and vecnorm.pkl safely (temp file, then rename).

    The viewer never sees a half-written file.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "tmp_model.zip")
    os.replace(folder / "tmp_model.zip", folder / "model.zip")
    env = model.get_env()
    if hasattr(env, "save"):
        env.save(str(folder / "tmp_vecnorm.pkl"))
        os.replace(folder / "tmp_vecnorm.pkl", folder / "vecnorm.pkl")


def write_progress(model, folder):
    """Steps trained so far, for the chain driver and the viewer."""
    path = Path(folder) / "progress.json"
    tmp = path.with_name("tmp_progress.json")
    tmp.write_text(json.dumps({"num_timesteps": int(model.num_timesteps)}))
    os.replace(tmp, path)


def mark_done(model, folder):
    """Final save: model, stats, progress and a DONE marker (in that order)."""
    save_latest(model, folder)
    write_progress(model, folder)
    (Path(folder) / "DONE").write_text("done\n")


def snapshot_time(folder):
    """Time of the newest saved model, or None when nothing is saved yet."""
    path = Path(folder) / "model.zip"
    return path.stat().st_mtime if path.exists() else None


class LatestSaver(BaseCallback):
    """Every `every_steps` training steps, save the current robot."""

    def __init__(self, folder, every_steps=100_000, snapshot_every=10_000_000):
        super().__init__()
        self.folder, self.every_steps = Path(folder), every_steps
        self.snapshot_every = snapshot_every
        self._next, self._next_snapshot = every_steps, snapshot_every

    def _on_training_start(self):
        """After a resume, count from where the run is (not from zero)."""
        done = self.num_timesteps
        self._next = done + self.every_steps
        self._next_snapshot = (done // self.snapshot_every + 1) * self.snapshot_every

    def _on_step(self):
        if self.num_timesteps >= self._next:
            save_latest(self.model, self.folder)
            write_progress(self.model, self.folder)
            self._next += self.every_steps
        if self.num_timesteps >= self._next_snapshot:
            snap = self.folder / f"ckpt_{self.num_timesteps // 1_000_000}M"
            save_latest(self.model, snap)
            self._next_snapshot += self.snapshot_every
        return True
