"""Easy-to-hard training for getting up.

Proven recipe (HumanUp arXiv 2502.12152, HoST arXiv 2502.08378, "Learning to
Get Up" arXiv 2205.00307): begin with an easier task and make it harder as the
policy succeeds. Two easy things here, both fading with one `difficulty`
number between 0 and 1 that rises when the robot gets up from reference starts:

* reference starts begin late in the human get-up (kneeling, crouching) and move
  towards lying flat;
* a lifting help on the pelvis, also from the floor, shrinks to nothing.

Each environment keeps its own difficulty (no talk between workers needed).
"""
from collections import deque

import numpy as np

from humanoid_football import getup_rewards as gr

START_REACH = 0.4         # share of the clip (counted from its end) used at difficulty 0
FULL_RANGE_CHANCE = 0.3   # these starts always use the whole clip (so nothing is forgotten)
WINDOW = 20               # reference episodes judged together
UP_RATE = 0.7             # success share that makes the task harder
UP_STEP = 0.1
REF_END = 0.9             # last tenth of a clip is standing already: never a start


class Difficulty:
    """Task hardness; goes up one step each time a window of tries mostly succeeds."""

    def __init__(self):
        self.value = 0.0
        self.results = deque(maxlen=WINDOW)

    def record(self, success):
        self.results.append(bool(success))
        if len(self.results) == WINDOW and np.mean(self.results) >= UP_RATE:
            self.value = min(1.0, self.value + UP_STEP)
            self.results.clear()


def ref_start_range(n_frames, difficulty, full_range):
    """(first, last) frame index a reference start may use."""
    hi = max(2, int(REF_END * n_frames))
    if full_range:
        return 0, hi
    reach = START_REACH + (1.0 - START_REACH) * difficulty
    lo = int(round(hi * (1.0 - reach)))
    return min(lo, hi - 1), hi


def lift_force(level, difficulty, mass, pelvis_z):
    """Upward help (N) on the pelvis, any posture, below standing height; fades to 0."""
    if level <= 0.0 or pelvis_z >= gr.ASSIST_MAX_Z:
        return 0.0
    return float(level * (1.0 - difficulty) * mass * gr.GRAVITY)
