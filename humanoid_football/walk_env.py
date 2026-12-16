"""Walking on a speed command (no ball in the observation).

Every few seconds the robot is told "walk forward at v m/s, turn at w rad/s"
(or "stand still"). Rewards live in `walk_rewards`; falling only ends the
episode. The same low-level walker is later steered by a simple ball planner.
"""
import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_football import walk_pose, walk_rewards as wr
from humanoid_football.env import FootballEnv, to_local, yaw_of

COMMAND_STEPS = 250             # a new order every 5 s (50 steps per second)
TILT_LIMIT = np.cos(np.radians(70.0))     # torso tilted more than 70 deg = fell
FAR_AWAY = (100.0, 100.0)       # the ball is parked out of the way


class WalkEnv(FootballEnv):
    """Observation = body state + current order + last action."""

    command = (0.0, 0.0)        # (forward m/s, turn rad/s) until reset picks one
    phase = 0.0                 # walking clock, see walk_rewards.gait_reward
    _stand_episode = False      # this whole episode is 'stand still'

    def __init__(self, **kwargs):
        super().__init__(stage=0, **kwargs)
        obs_size = len(self._observe(np.zeros(self.nu)))
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_size,),
                                            np.float64)
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                 for i in range(self.nu)]
        self.default_pos = walk_pose.default_pose(names)
        self.action_scale = walk_pose.action_scale(names)
        self._ctrl_scale, self._ctrl_offset = self.action_scale, self.default_pos
        root = self.model.body_rootid[self.pelvis]
        self._robot_geoms = np.where(
            self.model.body_rootid[self.model.geom_bodyid] == root)[0]
        self._names = names
        self._std = {walking: wr.pose_std(names, walking)
                     for walking in (False, True)}
        name2id, obj = mujoco.mj_name2id, mujoco.mjtObj
        self.floor = name2id(self.model, obj.mjOBJ_GEOM, "floor")
        self.feet = [name2id(self.model, obj.mjOBJ_GEOM, f"foot_{s}")
                     for s in "lr"]
        self.toes = [name2id(self.model, obj.mjOBJ_GEOM, f"toe_{s}")
                     for s in "lr"]
        self._foot_bodies = [name2id(self.model, obj.mjOBJ_BODY, f"foot_{s}")
                             for s in "lr"]
        self._foot_floor_z = np.zeros(2)
        self._prev_foot_xy = np.zeros((2, 2))

    # ---- feet --------------------------------------------------------------
    def _feet_on_ground(self):
        """[left, right]: is any part of that foot touching the floor?"""
        parts = [{self.feet[i], self.toes[i]} for i in range(2)]
        down = [False, False]
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self.floor in pair:
                for i in range(2):
                    down[i] = down[i] or bool(pair & parts[i])
        return down

    def _self_contact_forces(self):
        """Normal forces (N) of every touch between two parts of the robot."""
        mine, forces, out = set(self._robot_geoms), np.zeros(6), []
        for i, c in enumerate(self.data.contact[:self.data.ncon]):
            if c.geom1 in mine and c.geom2 in mine:
                mujoco.mj_contactForce(self.model, self.data, i, forces)
                out.append(float(forces[0]))
        return out

    def _self_contact_count(self):
        """How many robot parts are pressed against each other (> 10 N)."""
        return int(wr.self_contact_penalty(self._self_contact_forces())
                   / wr.SELF_CONTACT_WEIGHT)

    def _foot_state(self):
        """(height above standing height, speed) of both feet."""
        xyz = np.array([self.data.xpos[b] for b in self._foot_bodies])
        speed = np.linalg.norm(xyz[:, :2] - self._prev_foot_xy, axis=1) / self.dt
        self._prev_foot_xy = xyz[:, :2].copy()
        return xyz[:, 2] - self._foot_floor_z, speed

    # ---- Gymnasium API -----------------------------------------------------
    def _observe(self, last_action):
        rot = self._pelvis_rot()
        heading = yaw_of(rot)
        order = list(self._order())
        return np.concatenate([
            rot.T @ np.array([0.0, 0.0, -1.0]),         # which way is down
            [self.data.xpos[self.pelvis][2]],            # pelvis height
            self.data.qpos[7:7 + self.nu],               # joint angles
            to_local(self.data.qvel[:3], heading),       # body speed
            self.data.qvel[3:6],                         # body spin
            self.data.qvel[6:6 + self.nu],               # joint speeds
            order, [np.sin(2 * np.pi * self.phase),
                    np.cos(2 * np.pi * self.phase)],
            last_action]).astype(np.float64)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.put_ball([*FAR_AWAY, 0.11])
        self._stand_episode = wr.sample_episode_mode(self.np_random)
        self.command = self._sample_command()
        self.phase = float(self.np_random.random())
        self._start_in_default_pose()
        self._foot_floor_z = np.array([self.data.xpos[b][2]
                                       for b in self._foot_bodies])
        self._prev_foot_xy = np.array([self.data.xpos[b][:2]
                                       for b in self._foot_bodies])
        return self._observe(self.last_action), info

    def _start_in_default_pose(self):
        """Bent default pose (plus a little noise) with the soles on the floor."""
        noise = self.np_random.normal(0, 0.02, self.nu)
        self.data.qpos[7:7 + self.nu] = self.default_pos + noise
        foot_z = [self.data.xpos[b][2] for b in self._foot_bodies]
        mujoco.mj_forward(self.model, self.data)
        lowered = np.mean([self.data.xpos[b][2] for b in self._foot_bodies])
        self.data.qpos[2] -= lowered - 0.0774        # same sole height as before
        mujoco.mj_forward(self.model, self.data)

    def _fallen(self):
        return bool(self.data.xpos[self.pelvis][2] < 0.55
                    or self._upright() < TILT_LIMIT)

    def _order(self):
        """(forward m/s, sideways m/s, turn rad/s) the robot is told to do."""
        return self.command[0], 0.0, self.command[1]

    def _speed_reward(self, vel, yaw_rate, command_xy, turn):
        return wr.speed_reward(vel, yaw_rate, command_xy, turn)

    def _sample_command(self):
        return wr.sample_command(self.np_random, self._stand_episode)

    def _gait_freq(self):
        return wr.gait_freq(self.command[0])

    def _gait_reward(self, on_ground):
        return wr.gait_reward(self.phase, on_ground)

    def _no_fly(self, on_ground):
        return wr.no_fly_penalty(on_ground)

    def _reference_reward(self):
        scale = float(np.clip(self.command[0], 0.4, 1.0))
        return wr.reference_reward(self.data.qpos[7:7 + self.nu], self._names,
                                   self.phase, scale)

    def _score(self, action):
        """Reward for the step just simulated; falling ends the episode."""
        heading = yaw_of(self._pelvis_rot())
        vel = to_local(self.data.qvel[:3], heading)[:2]
        yaw_rate = float(self.data.cvel[self.pelvis][2])
        forward, sideways, turn = self._order()
        height, speed = self._foot_state()
        walking = any(v != 0.0 for v in (forward, sideways, turn))
        on_ground = self._feet_on_ground()
        reward = (self._speed_reward(vel, yaw_rate, (forward, sideways), turn)
                  + wr.upright_reward(self._upright())
                  + wr.pose_reward(self.data.qpos[7:7 + self.nu],
                                   self.default_pos, self._std[walking])
                  - wr.clearance_penalty(height, speed) * walking
                  + self._gait_reward(on_ground) * walking
                  + self._reference_reward() * walking
                  - wr.slip_penalty(speed, on_ground)
                  - self._no_fly(on_ground)
                  + wr.stand_still_reward(self._order(), on_ground, vel,
                                          self.data.xpos[self.pelvis][2])
                  - wr.self_contact_penalty(self._self_contact_forces())
                  - wr.body_rate_penalty(self.data.cvel[self.pelvis][:2])
                  - wr.action_rate_penalty(action, self.last_action))
        fell = self._fallen()
        info = {"fell": fell, "command": self.command,
                "forward_speed": float(vel[0]), "side_speed": float(vel[1]),
                "yaw_rate": yaw_rate,
                "foot_height": height.tolist()}
        self.phase = wr.next_phase(self.phase, self.dt, self._gait_freq())
        if self.steps % COMMAND_STEPS == 0:
            self.command = self._sample_command()
        return reward, fell, info
