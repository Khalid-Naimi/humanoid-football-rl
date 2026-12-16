"""Human gait cycles (walk, run, sprint) retargeted to our robot: the locomotion reference.

A cycle runs from one left-foot lift-off to the next, stored as 34 joint angles on
an equal-phase grid, with its mean forward speed and duration. The locomotion
env picks a cycle near the ordered speed, runs its clock at that cycle's stride
rate and rewards copying its joint angles. Data: LAFAN1 (CC BY-NC-ND 4.0, git-ignored).
"""
from pathlib import Path

import numpy as np

from humanoid_football import walk_rewards as wr

GAIT_PATH = Path(__file__).resolve().parent.parent / "assets" / "gait_ref.npz"
PHASE_STEPS = 50
PERIOD_RANGE = (0.35, 1.6)             # s per stride (left foot to left foot)
MIN_SPEED, MAX_TURN, MIN_STRAIGHT = 0.3, 0.35, 0.95
SPEED_SLACK = 0.15                     # m/s: random choice among cycles this close to the best match
REF_WEIGHT, REF_STD = 3.0, 0.4         # reward for copying the human (rad, mean over joints)


def lift_offs(foot_z, threshold):
    """Frames where the foot leaves the ground (was planted, now in the air)."""
    planted = np.asarray(foot_z) < threshold
    return np.where(planted[:-1] & ~planted[1:])[0] + 1


def heading(root):
    """Direction of travel (rad) from the root path."""
    step = np.diff(root[:, :2], axis=0)
    return np.arctan2(step[:, 1], step[:, 0])


def find_cycles(foot_z, root, rate, facing, margin=0.03):
    """[{start, end, speed, period}] for straight, forward cycles of sane length.

    facing: frames x 2, the direction the body faces (to drop backward walking)."""
    offs = lift_offs(foot_z, float(np.min(foot_z)) + margin)
    out = []
    for start, end in zip(offs[:-1], offs[1:]):
        period = (end - start) / rate
        path = root[start:end + 1, :2]
        walked = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        direct = path[-1] - path[0]
        speed = float(np.linalg.norm(direct)) / period
        if not PERIOD_RANGE[0] <= period <= PERIOD_RANGE[1] or speed < MIN_SPEED:
            continue
        turn = np.unwrap(heading(root[start:end + 1]))
        if turn.max() - turn.min() > MAX_TURN or np.linalg.norm(direct) < MIN_STRAIGHT * walked:
            continue
        if np.dot(direct, np.mean(facing[start:end + 1], axis=0)) <= 0:
            continue                                  # walking backwards
        out.append({"start": int(start), "end": int(end), "speed": speed, "period": period})
    return out


def drop_odd_periods(cycles, bin_width=0.5, tolerance=(0.8, 1.25)):
    """Remove cycles whose duration is far from the typical one at their speed.

    A missed or doubled foot contact makes a half or double stride; those would
    teach the wrong shape. Typical = median of the speed bin.
    """
    bins = {}
    for c in cycles:
        bins.setdefault(int(c["speed"] / bin_width), []).append(c["period"])
    median = {b: float(np.median(v)) for b, v in bins.items()}
    return [c for c in cycles
            if tolerance[0] <= c["period"] / median[int(c["speed"] / bin_width)] <= tolerance[1]]


def resample_cycle(q, steps=PHASE_STEPS):
    """(frames, joints) of one cycle -> `steps` equal phase steps (phase 0 .. 1 - 1/steps)."""
    t_in = np.linspace(0.0, 1.0, len(q))
    t_out = np.arange(steps) / steps
    return np.stack([np.interp(t_out, t_in, q[:, j]) for j in range(q.shape[1])], 1)


def save(path, speeds, periods, q):
    np.savez(path, speeds=np.asarray(speeds), periods=np.asarray(periods), q=np.asarray(q))


class GaitLibrary:
    """Pick a human cycle by speed, read its pose at a phase, score a robot pose."""

    def __init__(self, path=GAIT_PATH):
        data = np.load(path)
        self.speeds, self.periods, self.q = data["speeds"], data["periods"], data["q"]
        order = np.argsort(self.speeds)
        self._sorted_speed, self._sorted_period = self.speeds[order], self.periods[order]

    def pick(self, speed, rng):
        """A random cycle among those about as close to the wanted speed as the best one."""
        gap = np.abs(self.speeds - speed)
        near = np.where(gap <= max(gap.min(), 0.0) + SPEED_SLACK)[0]
        i = int(rng.choice(near))
        return {"speed": float(self.speeds[i]), "period": float(self.periods[i]), "q": self.q[i]}

    def frequency(self, speed):
        """Typical strides per second at this speed (smoothed over the whole library)."""
        spread = 0.5
        weight = np.exp(-((self._sorted_speed - speed) / spread) ** 2)
        if weight.sum() < 1e-9:
            weight = np.exp(-((self._sorted_speed - speed) / 5.0) ** 2)
        return float(np.sum(weight / self._sorted_period) / weight.sum())

    @staticmethod
    def pose(cycle, phase):
        """Joint angles of the cycle at a phase in [0, 1] (wraps around)."""
        q = cycle["q"]
        x = (phase % 1.0) * len(q)
        i, frac = int(x) % len(q), x - int(x)
        return (1 - frac) * q[i] + frac * q[(i + 1) % len(q)]

    def reward(self, cycle, phase, joints):
        error = float(np.mean((np.asarray(joints) - self.pose(cycle, phase)) ** 2))
        return REF_WEIGHT * wr.track(error, REF_STD ** 2)
