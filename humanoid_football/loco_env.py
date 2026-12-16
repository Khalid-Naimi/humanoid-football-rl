"""Locomotion for football: walk, run to 2 m/s, back-pedal, side-step, turn, stop.

Same observation layout as `WalkEnv` (order = forward, sideways, turn), so the
walker's weights can start this stage. New compared with the walker (Opus plan,
Dec 2026): faster orders, back and side steps, random pushes on the pelvis,
random physics (mass, floor friction, motor strength), a motor torque-speed
limit (torque falls linearly to 10% at 30 rad/s, a typical servo no-load speed;
guess) and a random one-step (20 ms) action delay. `randomize=False` gives the
clean robot for the pass/fail check.
"""
from pathlib import Path

import numpy as np

from humanoid_football import gait_lib as gl
from humanoid_football import walk_rewards as wr
from humanoid_football.walk_env import WalkEnv

MAX_RUN, MAX_BACK, MAX_SIDE, MAX_TURN = 2.0, 0.6, 0.5, 1.0     # m/s, m/s, m/s, rad/s
LIFT_OFF_PHASE = 0.05           # the human stride starts at left lift-off; our clock's left swing starts here
RUN_FADE = (1.2, 1.6)           # m/s: walking-gait terms fade out here (running has flight)
STAND_CHANCE = 0.15
FREQ_RUN = 1.4                  # strides per second at 2 m/s (same clock as the walker up to 1 m/s)
PUSH_CHANCE, PUSH_FORCE_MAX, PUSH_STEPS = 0.5, 350.0, 5     # N on the pelvis for 0.1 s
PUSH_FIRST = 100                # steps before a test shove (a fixed push comes once)
PUSH_GAP = (100, 250)           # steps between pushes
TORQUE_OMEGA, MIN_TORQUE_SHARE = 30.0, 0.1
MASS_RANGE, FRICTION_RANGE, GAIN_RANGE = (0.9, 1.1), (0.7, 1.3), (0.85, 1.15)
TORQUE_RANGE, DELAY_CHANCE = (0.9, 1.0), 0.5


def sample_loco_command(rng, always_stand=False):
    """(forward m/s, sideways m/s, turn rad/s): stand, turn, back, side, or forward up to 2."""
    if always_stand or rng.random() < STAND_CHANCE:
        return 0.0, 0.0, 0.0
    kind = rng.random()
    if kind < 0.10:                                   # turn on the spot
        return 0.0, 0.0, float(rng.choice([-1, 1]) * rng.uniform(0.2, MAX_TURN))
    if kind < 0.25:                                   # walk backwards
        return (float(rng.uniform(-MAX_BACK, -0.2)), 0.0,
                float(rng.uniform(-0.5, 0.5)))
    if kind < 0.40:                                   # side-step
        return (0.0, float(rng.choice([-1, 1]) * rng.uniform(0.2, MAX_SIDE)),
                float(rng.uniform(-0.3, 0.3)))
    forward = float(rng.uniform(0.3, MAX_RUN))
    room = float(np.clip(1.0 - (forward - 0.5) / 1.5, 0.2, 1.0))   # fast = straight
    side = float(rng.uniform(-MAX_SIDE, MAX_SIDE) * room) if rng.random() < 0.3 else 0.0
    return forward, side, float(rng.uniform(-MAX_TURN, MAX_TURN) * room)


def loco_freq(speed):
    """Strides per second: the walker's clock up to 1 m/s (walk10 follows it), then 1.3 -> 1.4."""
    if speed <= 1.0:
        return wr.gait_freq(speed)
    t = float(np.clip((speed - 1.0) / (MAX_RUN - 1.0), 0.0, 1.0))
    return wr.FREQ_FAST + (FREQ_RUN - wr.FREQ_FAST) * t


def gait_weight(speed):
    """1 for walking, 0 for running, a ramp in between (the step pattern is a walking one)."""
    return float(np.clip((RUN_FADE[1] - speed) / (RUN_FADE[1] - RUN_FADE[0]), 0.0, 1.0))


class LocoEnv(WalkEnv):
    """Observation = body state + order (forward, sideways, turn) + clock + last action."""

    command = (0.0, 0.0, 0.0)
    _pushes = False
    _delay = 0
    _push_left = _push_wait = 0
    _push_fixed = None
    _push_vec = np.zeros(2)
    _torque_scale = 1.0

    def __init__(self, randomize=True, gait_path=gl.GAIT_PATH, **kwargs):
        self._randomize = randomize
        self._gait = gl.GaitLibrary(gait_path) if gait_path and Path(gait_path).exists() else None
        self._cycle = None
        super().__init__(**kwargs)
        model = self.model
        self._base_mass, self._base_inertia = model.body_mass.copy(), model.body_inertia.copy()
        self._base_gain, self._base_bias = model.actuator_gainprm.copy(), model.actuator_biasprm.copy()
        self._base_force = model.actuator_forcerange.copy()
        self._base_floor_friction = float(model.geom_friction[self.floor][0])
        self._soles = [*self.feet, *self.toes]
        self._base_sole_friction = model.geom_friction[self._soles, 0].copy()
        self._robot_bodies = model.body_rootid == model.body_rootid[self.pelvis]
        self._dof = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self._pending = np.zeros(self.nu)

    def new_obs_slots(self):
        """Observation index of the sideways order, which the walker never used."""
        return [self.observation_space.shape[0] - self.nu - 4]

    # ---- orders ------------------------------------------------------------
    def _order(self):
        return self.command

    def _sample_command(self):
        command = sample_loco_command(self.np_random, self._stand_episode)
        self._pick_cycle(command[0])
        return command

    def _pick_cycle(self, speed):
        """The human stride to copy for an ordered forward speed (none if standing or backing)."""
        self._cycle = (self._gait.pick(speed, self.np_random)
                       if self._gait is not None and speed > gl.MIN_SPEED else None)

    def _speed(self):
        return float(np.hypot(self.command[0], self.command[1]))

    def _gait_freq(self):
        return loco_freq(self._speed())

    def _gait_reward(self, on_ground):
        return gait_weight(self._speed()) * wr.gait_reward(self.phase, on_ground)

    def _no_fly(self, on_ground):
        return gait_weight(self._speed()) * wr.no_fly_penalty(on_ground)

    def _reference_reward(self):
        """Copy a real human stride of about this speed; else the simple walking pattern."""
        forward = self.command[0]
        if forward <= 0.3:
            return 0.0
        if self._cycle is not None:
            return self._gait.reward(self._cycle, self.phase - LIFT_OFF_PHASE,
                                     self.data.qpos[7:7 + self.nu])
        return gait_weight(self._speed()) * wr.reference_reward(
            self.data.qpos[7:7 + self.nu], self._names, self.phase,
            float(np.clip(forward, 0.4, 1.5)))

    def _speed_reward(self, vel, yaw_rate, command_xy, turn):
        """Faster orders get a wider tolerance (else 1 m/s when told 2 gives no signal)."""
        scale = max(1.0, self._speed())
        return wr.speed_reward(np.asarray(vel) / scale, yaw_rate,
                               np.asarray(command_xy) / scale, turn)

    # ---- Gymnasium API -----------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        options = options or {}
        randomize = bool(options.get("randomize", self._randomize))
        self._randomise_physics(randomize)
        self._start_pushes(options, randomize)
        if "command" in options:
            self.command = tuple(float(v) for v in options["command"])
            self._pick_cycle(self.command[0])
        self._pending = np.zeros(self.nu)
        return self._observe(self.last_action), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        applied = self._pending if self._delay else action
        self._pending = action
        self._limit_torque()
        self._apply_push()
        obs, reward, terminated, truncated, info = super().step(applied)
        if self._delay:                      # show the newest action, the one he just chose
            self.last_action = action
            obs = self._observe(action)
        return obs, reward, terminated, truncated, info

    # ---- physics changes ---------------------------------------------------
    def _randomise_physics(self, enabled):
        """New mass, floor friction, motor strength and delay for this episode."""
        rng, model = self.np_random, self.model
        draw = (lambda lo_hi: float(rng.uniform(*lo_hi))) if enabled else (lambda _: 1.0)
        mass, friction, gain = draw(MASS_RANGE), draw(FRICTION_RANGE), draw(GAIN_RANGE)
        self._torque_scale = draw(TORQUE_RANGE)
        model.body_mass[:] = self._base_mass
        model.body_mass[self._robot_bodies] *= mass
        model.body_inertia[:] = self._base_inertia
        model.body_inertia[self._robot_bodies] *= mass
        model.geom_friction[self.floor, 0] = self._base_floor_friction * friction
        model.geom_friction[self._soles, 0] = self._base_sole_friction * friction   # MuJoCo takes the larger
        model.actuator_gainprm[:, 0] = self._base_gain[:, 0] * gain
        model.actuator_biasprm[:, 1:3] = self._base_bias[:, 1:3] * gain
        self._delay = int(enabled and rng.random() < DELAY_CHANCE)

    def _limit_torque(self):
        """Motors lose torque as they spin faster (linear to 10% at 30 rad/s)."""
        share = np.clip(1.0 - np.abs(self.data.qvel[self._dof]) / TORQUE_OMEGA,
                        MIN_TORQUE_SHARE, 1.0)
        limit = self._base_force[:, 1] * self._torque_scale * share
        self.model.actuator_forcerange[:, 0] = -limit
        self.model.actuator_forcerange[:, 1] = limit

    # ---- pushes ------------------------------------------------------------
    def _start_pushes(self, options, randomize):
        self._push_fixed = options.get("push")
        self._pushes = bool(self._push_fixed or (randomize and self.np_random.random() < PUSH_CHANCE))
        self._push_left = 0
        self._push_wait = PUSH_FIRST if self._push_fixed else int(self.np_random.integers(*PUSH_GAP))

    def _apply_push(self):
        """A short horizontal shove on the pelvis now and then (always cleared first)."""
        force = self.data.xfrc_applied[self.pelvis]
        force[:] = 0.0
        if not self._pushes:
            return
        if self._push_left > 0:
            self._push_left -= 1
            force[:2] = self._push_vec
        elif self._push_wait > 0:
            self._push_wait -= 1
        else:
            size = self._push_fixed or self.np_random.uniform(0.3, 1.0) * PUSH_FORCE_MAX
            angle = self.np_random.uniform(0.0, 2.0 * np.pi)
            self._push_vec = size * np.array([np.cos(angle), np.sin(angle)])
            self._push_left = PUSH_STEPS - 1
            self._push_wait = (10 ** 9 if self._push_fixed
                               else int(self.np_random.integers(*PUSH_GAP)))   # a test shoves once
            force[:2] = self._push_vec
