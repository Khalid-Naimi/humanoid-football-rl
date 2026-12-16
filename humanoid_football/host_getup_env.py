"""Get up from the floor the HoST way (arXiv 2502.08378): a fading pull, four reward groups.

Start lying (or in a squat), get an upward pull on the body from the first step,
and lose the pull step by step each time a window of tries ends standing. The pull
acts only below standing height, so being up never counts as help. The reward is
reported in groups for the multi-critic PPO (`multicritic.py`).

Two versions: `HostGetUpEnv` learns from scratch (same observation as GetUpEnv);
`HostTrackGetUpEnv` also follows the retargeted human get-up clips (the clips are
the base of every skill): reference starts, the human target in the observation,
a clip for every lying start, and a fifth reward group for copying the human.
"""
import numpy as np

from humanoid_football import getup_curriculum as cur
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.getup_track_env import GetUpTrackEnv

HOST_EPISODE_STEPS = 500        # 10 s: more time for the slow part
HOST_MODES = ("back", "front", "side", "random", "squat")
HOST_WEIGHTS = (0.30, 0.30, 0.15, 0.10, 0.15)
LYING_MODES = ("back", "front", "side", "random")
FULL_PULL = 1.0                 # share of body weight at the start
HOST_REF_CHANCE = 0.4           # share of tries that start from a human pose (with clips)


class HostPull:
    """Mixin: the fading pull and the episode length (put it before the env class)."""

    episode_steps = HOST_EPISODE_STEPS

    def _sample_assist(self, options):
        return float(options["assist"]) if "assist" in options else FULL_PULL

    def _record_try(self):
        """Tries from lying judge the pull (a squat or a mid-clip start is too easy)."""
        if self.steps > 0 and self._mode in LYING_MODES:
            self._difficulty.record(self.first_stand_step is not None)

    def _help_force(self, pelvis_z):
        return cur.lift_force(self.assist, self._difficulty.value, self._mass, pelvis_z)


class HostGetUpEnv(HostPull, GetUpEnv):
    """Lying starts only, pulled up at first, rewards in four groups, no clips."""

    def __init__(self, **kwargs):
        super().__init__(ref_path=None, **kwargs)

    def _pick_mode(self):
        return str(self.np_random.choice(HOST_MODES, p=HOST_WEIGHTS))


class HostTrackGetUpEnv(HostPull, GetUpTrackEnv):
    """The same, plus the human clips as the base: five reward groups (the fifth copies the human)."""

    mimic_group = True

    def _pick_mode(self):
        if self._refs and self.np_random.random() < HOST_REF_CHANCE:
            return "ref"
        return str(self.np_random.choice(HOST_MODES, p=HOST_WEIGHTS))
