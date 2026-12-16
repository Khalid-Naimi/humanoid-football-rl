"""Get up by following a human clip: the robot sees the pose it should be at.

Plain `GetUpEnv` found its own way to sit up and stopped there. Here every
episode that has a clip (reference starts, and lying starts, which get a clip of
the way he really lies: back, front or side) also shows the robot the human
pose a few steps ahead, how far through the get-up that is, and pays double for
matching it (DeepMimic / "Learning to Get Up", arXiv 2205.00307). After the
clip ends the target stays the last frame: standing.

The new numbers are appended at the end of the observation, so the old
get-up weights can be widened and reused (`init_utils.widened_start`).
"""
import numpy as np

from humanoid_football import motion_retarget as mr
from humanoid_football.getup_env import GetUpEnv

JOINTS = 34
PHASE_SHARE = 0.6           # a lying start may join the clip in its first 60%
PHASE_CHOICES = 5           # pick at random among the best-fitting few (variety)
TARGET_DIMS = 6 + JOINTS    # has-clip, phase, pelvis height, down vector (3), joint angles
LOOKAHEAD = 3               # steps (60 ms) ahead of where the human is now
MIMIC_SCALE = 2.0


class GetUpTrackEnv(GetUpEnv):
    """GetUpEnv + the human target in the observation + a clip for every lying start."""

    mimic_scale = MIMIC_SCALE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.nu == JOINTS, "target block is sized for 34 motors"
        for motion in self._refs:        # which way is down, per clip frame (for matching starts)
            motion["down"] = np.array([self._ref_down(quat) for quat in motion["pelvis_quat"]])

    def _target_block(self):
        """[has clip, phase 0..1, pelvis height, down vector (3), joint angles (34)]."""
        if self._ref is None:
            return np.zeros(TARGET_DIMS)
        motion, start = self._ref
        last = len(motion["q"]) - 1
        at = start + self.steps + LOOKAHEAD
        i = min(at, last)
        down = self._ref_down(motion["pelvis_quat"][i])
        return np.concatenate([[1.0, min(1.0, at / max(1, last)), motion["pelvis_pos"][i][2]],
                               down, motion["q"][i]])

    def _observe(self, last_action):
        return np.concatenate([super()._observe(last_action), self._target_block()])

    def _drop_fallen(self, mode):
        """Fall as usual, then join a clip of the kind he ended up lying in, at the frame
        that looks most like how he lies now (the human may already be on the floor)."""
        super()._drop_fallen(mode)
        same_kind = [m for m in self._refs if m["kind"] == mr.lying_kind(self._pelvis_rot())]
        if same_kind:
            self._ref = self._best_phase(same_kind)

    def _best_phase(self, motions):
        """(clip, frame) whose pose is closest to the current one (joints, height, tilt)."""
        down = self._pelvis_rot().T @ np.array([0.0, 0.0, -1.0])
        pose, height = self.data.qpos[7:7 + self.nu], float(self.data.xpos[self.pelvis][2])
        scored = []
        for motion in motions:
            last = max(1, int(PHASE_SHARE * len(motion["q"])))
            joints = np.mean((motion["q"][:last] - pose) ** 2, axis=1)
            tilt = np.sum((motion["down"][:last] - down) ** 2, axis=1)
            gap = (motion["pelvis_pos"][:last, 2] - height) ** 2
            cost = joints / 0.6 + gap / 0.4 ** 2 + tilt / 1.5
            scored += [(c, motion, i) for i, c in enumerate(cost)]
        scored.sort(key=lambda item: item[0])
        _, motion, index = scored[int(self.np_random.integers(min(PHASE_CHOICES, len(scored))))]
        return motion, index
