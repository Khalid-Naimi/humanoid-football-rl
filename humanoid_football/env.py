"""Football game for the robot, in the standard Gymnasium format."""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_football import rewards
from humanoid_football.ball_air import BallAir
from humanoid_football.scene import (BALL_RADIUS, ball_in_goal, ball_out,
                                     build_model, player_out)

FALL_HEIGHT = 0.55      # pelvis lower than this = fallen
FALL_UPRIGHT = 0.4      # torso more tilted than this = fallen


def yaw_of(rot):
    """Heading angle (rad) of a 3x3 rotation matrix."""
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def to_local(vec, heading):
    """Rotate a world vector into the robot's heading frame."""
    c, s = np.cos(-heading), np.sin(-heading)
    x, y = vec[0], vec[1]
    out = np.array(vec, dtype=np.float64)
    out[0], out[1] = c * x - s * y, s * x + c * y
    return out


class FootballEnv(gym.Env):
    """One robot, one ball, one goal (east). Action = 32 joint targets."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, stage=3, pitch_length=30.0, pitch_width=20.0,
                 max_steps=1000, frame_skip=10):
        self.stage, self.length, self.width = stage, pitch_length, pitch_width
        self.max_steps, self.frame_skip = max_steps, frame_skip
        self.model = build_model(pitch_length, pitch_width)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * frame_skip
        self.goal_pos = np.array([pitch_length / 2, 0.0, 0.0])
        self._find_ids()
        self._ball_air = BallAir(self.model)
        self.nu = self.model.nu
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)
        obs_size = len(self._observe(np.zeros(self.nu)))
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,),
                                            np.float64)
        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_low, self._ctrl_high = low, high
        self._ctrl_scale = np.maximum(np.abs(low), np.abs(high))
        self._ctrl_offset = np.zeros(self.nu)
        self.steps = 0
        self.prev_dist = 0.0
        self.last_action = np.zeros(self.nu)

    def _find_ids(self):
        name2id = mujoco.mj_name2id
        obj = mujoco.mjtObj
        self.pelvis = name2id(self.model, obj.mjOBJ_BODY, "pelvis")
        self.torso = name2id(self.model, obj.mjOBJ_BODY, "torso")
        self.ball_body = name2id(self.model, obj.mjOBJ_BODY, "ball")
        ball_joint = name2id(self.model, obj.mjOBJ_JOINT, "ball_free")
        self.ball_q = self.model.jnt_qposadr[ball_joint]
        self.ball_v = self.model.jnt_dofadr[ball_joint]

    # ---- reading the world -------------------------------------------------
    def _ball_pos(self):
        return self.data.xpos[self.ball_body].copy()

    def _ball_vel(self):
        return self.data.qvel[self.ball_v:self.ball_v + 3].copy()

    def _pelvis_rot(self):
        return self.data.xmat[self.pelvis].reshape(3, 3)

    def _observe(self, last_action):
        rot = self._pelvis_rot()
        heading = yaw_of(rot)
        pelvis = self.data.xpos[self.pelvis]
        ball_rel = to_local(self._ball_pos() - pelvis, heading)
        goal_rel = to_local(self.goal_pos - pelvis, heading)[:2]
        return np.concatenate([
            rot.T @ np.array([0.0, 0.0, -1.0]),         # which way is down
            [pelvis[2]],                                 # pelvis height
            self.data.qpos[7:7 + self.nu],               # joint angles
            to_local(self.data.qvel[:3], heading),       # body speed
            self.data.qvel[3:6],                         # body spin
            self.data.qvel[6:6 + self.nu],               # joint speeds
            ball_rel, to_local(self._ball_vel(), heading), goal_rel,
            last_action]).astype(np.float64)

    def _upright(self):
        return float(self.data.xmat[self.torso][8])

    def _dist_to_ball(self):
        diff = self._ball_pos()[:2] - self.data.xpos[self.pelvis][:2]
        return float(np.linalg.norm(diff))

    # ---- placing things ----------------------------------------------------
    def put_ball(self, pos, vel=(0.0, 0.0, 0.0)):
        """Place the ball (used by reset and by tests)."""
        self.data.qpos[self.ball_q:self.ball_q + 3] = pos
        self.data.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        self.data.qvel[self.ball_v:self.ball_v + 3] = vel
        self.data.qvel[self.ball_v + 3:self.ball_v + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _random_start(self):
        rng = self.np_random
        yaw = rng.uniform(-np.pi, np.pi) if self.stage >= 1 else 0.0
        self.data.qpos[:2] = [rng.uniform(-8, 0), rng.uniform(-4, 4)]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[7:7 + self.nu] += rng.normal(0, 0.02, self.nu)
        angle, dist = rng.uniform(-np.pi, np.pi), rng.uniform(3, 7)
        ball = self.data.qpos[:2] + dist * np.array([np.cos(angle),
                                                     np.sin(angle)])
        limit = np.array([self.length, self.width]) / 2 - 1.0
        self.put_ball([*np.clip(ball, -limit, limit), BALL_RADIUS])

    # ---- Gymnasium API -----------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._random_start()
        self.steps = 0
        self.prev_dist = self._dist_to_ball()
        self.last_action = np.zeros(self.nu)
        return self._observe(self.last_action), {}

    def _ctrl_target(self, action):
        """Motor targets (rad) for an action in [-1, 1]."""
        return action * self._ctrl_scale + self._ctrl_offset

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = np.clip(self._ctrl_target(action),
                                    self._ctrl_low, self._ctrl_high)
        for _ in range(self.frame_skip):
            self._ball_air.apply(self.data)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        reward, terminated, info = self._score(action)
        truncated = self.steps >= self.max_steps
        self.last_action = action
        return (self._observe(action), reward, terminated,
                bool(truncated and not terminated), info)

    def _out_of_bounds(self):
        """(ball_out, player_out): boundary rule, active from stage 1."""
        if self.stage < 1:
            return False, False
        return (ball_out(self._ball_pos(), self.length, self.width),
                player_out(self.data.xpos[self.pelvis], self.length,
                           self.width))

    def _fallen(self):
        return (self.data.xpos[self.pelvis][2] < FALL_HEIGHT
                or self._upright() < FALL_UPRIGHT)

    def _score(self, action):
        """Reward, terminated flag and info for the step just simulated."""
        pelvis_z = self.data.xpos[self.pelvis][2]
        limit = np.maximum(self.model.actuator_forcerange[:, 1], 1e-8)
        effort = float(np.mean((self.data.actuator_force / limit) ** 2))
        dist = self._dist_to_ball()
        reward = rewards.step_reward(
            self.stage,
            rewards.stand_reward(self._upright(), pelvis_z, effort),
            rewards.approach_reward(self.prev_dist, dist, self.dt),
            rewards.kick_reward(self._ball_vel(), self._ball_pos(),
                                self.goal_pos),
            rewards.smoothness_penalty(action, self.last_action))
        self.prev_dist = dist
        goal = self.stage >= 3 and ball_in_goal(self._ball_pos(),
                                                self.length) == 1
        if goal:
            reward += rewards.GOAL_BONUS
        fell = self._fallen()
        ball_gone, player_gone = self._out_of_bounds()
        if fell:
            reward += rewards.FALL_PENALTY
        if ball_gone or player_gone:
            reward += rewards.OUT_PENALTY
        info = {"goal": bool(goal), "fell": fell, "ball_out": ball_gone,
                "player_out": player_gone}
        return reward, bool(goal or fell or ball_gone or player_gone), info
