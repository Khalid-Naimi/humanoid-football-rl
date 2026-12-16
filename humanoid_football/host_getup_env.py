"""Get up from the floor the HoST way (arXiv 2502.08378): no clips, a fading pull.

The human clips had the feet floating while rising (physically impossible for
this robot), so this stage learns from scratch like HoST: start lying (or in a
squat), get an upward pull on the body from the first step, and lose the pull
step by step each time a window of tries ends standing. The pull acts only below
standing height, so being up never counts as help. The reward is reported in four
groups for the multi-critic PPO (`multicritic.py`). Same observation as GetUpEnv.
"""
import numpy as np

from humanoid_football import getup_curriculum as cur
from humanoid_football.getup_env import GetUpEnv

HOST_EPISODE_STEPS = 500        # 10 s: more time for the slow part
HOST_MODES = ("back", "front", "side", "random", "squat")
HOST_WEIGHTS = (0.30, 0.30, 0.15, 0.10, 0.15)
FULL_PULL = 1.0                 # share of body weight at the start


class HostGetUpEnv(GetUpEnv):
    """Lying starts only, pulled up at first, rewards in four groups."""

    episode_steps = HOST_EPISODE_STEPS

    def __init__(self, **kwargs):
        super().__init__(ref_path=None, **kwargs)

    def _pick_mode(self):
        return str(self.np_random.choice(HOST_MODES, p=HOST_WEIGHTS))

    def _sample_assist(self, options):
        return float(options["assist"]) if "assist" in options else FULL_PULL

    def _record_try(self):
        """Every try from lying counts (a squat is too easy to judge the pull by)."""
        if self.steps > 0 and self._mode != "squat":
            self._difficulty.record(self.first_stand_step is not None)

    def _help_force(self, pelvis_z):
        return cur.lift_force(self.assist, self._difficulty.value, self._mass, pelvis_z)
