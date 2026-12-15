"""Air drag and spin curve (Magnus force) for the football.

MuJoCo's own fluid model would also add drag to every robot body, so the ball
forces are applied by hand to the ball only (data.xfrc_applied).

Numbers: air density 1.2 kg/m3, ball area pi*r^2. Drag coefficient 0.47 at
walking-pass speeds, falling to 0.25 above the "drag crisis" (about 12-15 m/s
for a smooth football; Physics Today 'Power and spin in the beautiful game').
Lift coefficient = 0.7 x spin ratio, capped at 0.3 (typical sports-ball range;
a calibrated guess, not measured on this ball).
"""
import mujoco
import numpy as np

from humanoid_football.scene import BALL_RADIUS

AIR_DENSITY = 1.2
BALL_AREA = float(np.pi * BALL_RADIUS ** 2)
CD_SLOW, CD_FAST = 0.47, 0.25
CRISIS_START, CRISIS_END = 12.0, 15.0       # m/s
LIFT_PER_SPIN, LIFT_MAX = 0.7, 0.3
MIN_SPEED = 1e-3


def drag_coefficient(speed):
    """0.47 for a slow ball, 0.25 for a fast one, smooth change in between."""
    mix = np.clip((speed - CRISIS_START) / (CRISIS_END - CRISIS_START), 0.0, 1.0)
    return float(CD_SLOW + (CD_FAST - CD_SLOW) * mix)


def air_force(velocity, spin):
    """Force (N, world frame) on the ball: drag against the motion plus Magnus."""
    speed = float(np.linalg.norm(velocity))
    if speed < MIN_SPEED:
        return np.zeros(3)
    dynamic = 0.5 * AIR_DENSITY * BALL_AREA * speed
    force = -dynamic * drag_coefficient(speed) * np.asarray(velocity, dtype=float)
    cross = np.cross(spin, velocity)
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm > 1e-9:
        spin_ratio = BALL_RADIUS * cross_norm / speed ** 2
        lift = min(LIFT_MAX, LIFT_PER_SPIN * spin_ratio)
        force = force + dynamic * speed * lift * cross / cross_norm
    return force


class BallAir:
    """Applies the air force to the ball body before every physics step."""

    def __init__(self, model):
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

    def apply(self, data):
        velocity = data.cvel[self.body][3:6]
        spin = data.cvel[self.body][:3]
        data.xfrc_applied[self.body, :3] = air_force(velocity, spin)
        data.xfrc_applied[self.body, 3:] = 0.0
