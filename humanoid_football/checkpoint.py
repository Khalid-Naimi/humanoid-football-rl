"""Save the newest robot during training so the viewer can reload it live."""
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


def snapshot_time(folder):
    """Time of the newest saved model, or None when nothing is saved yet."""
    path = Path(folder) / "model.zip"
    return path.stat().st_mtime if path.exists() else None


class LatestSaver(BaseCallback):
    """Every `every_steps` training steps, save the current robot."""

    def __init__(self, folder, every_steps=100_000):
        super().__init__()
        self.folder, self.every_steps = Path(folder), every_steps
        self._next = every_steps

    def _on_step(self):
        if self.num_timesteps >= self._next:
            save_latest(self.model, self.folder)
            self._next += self.every_steps
        return True
