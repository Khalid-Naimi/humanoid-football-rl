"""Learn to copy the reference kick (no ball yet).

The action is a small correction on top of the reference pose of the next
step: target = reference + 0.4 rad * action. Episodes start at a random point
of the clip (reference state initialisation) so every part of the kick is
practised. After the clip the reference blends back to the walker's default
pose, so the robot ends up standing ready to walk again.
"""
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_football import kick_retarget as kr
from humanoid_football import walk_rewards as wr
from humanoid_football.env import to_local, yaw_of
from humanoid_football.walk_env import WalkEnv

CLIP = Path(__file__).resolve().parent.parent / "assets" / "kick_ref_r.npz"
RESIDUAL = 0.4              # rad of correction for action = 1
BLEND_STEPS = 30            # 0.6 s from the last kick pose back to default
RECOVERY_STEPS = 50         # 1 s of standing after the clip
START_NOISE = 0.03
SIGMA_JOINT, SIGMA_BODY, SIGMA_VEL = 0.3, 0.3, 1.0
SIGMA_ANCHOR, SIGMA_ORI = 0.3, 0.4
W_JOINT, W_BODY, W_VEL, W_ANCHOR, W_ORI = 1.0, 1.0, 1.0, 0.5, 0.5
W_SELF_CONTACT = 0.1
MAX_PELVIS_ERROR, MAX_FOOT_ERROR, MAX_ORI_ERROR = 0.25, 0.25, 0.8
TRACKED = ("pelvis", "torso", "head", "thigh_l", "thigh_r", "shank_l", "shank_r",
           "foot_l", "foot_r", "upper_arm_l", "upper_arm_r", "forearm_l",
           "forearm_r")


def rotation_angle(r_a, r_b):
    """Angle (rad) of the rotation taking orientation b to orientation a."""
    cos = (np.trace(r_a.T @ r_b) - 1.0) / 2.0
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def quat_to_mat(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=np.float64))
    return mat.reshape(3, 3)


class KickEnv(WalkEnv):
    """Observation = body state + next reference pose + anchor errors + clock."""

    RECOVERY_STEPS = RECOVERY_STEPS
    t0 = 0                       # clip step the episode started at
    steps = 0                    # (class defaults: the base class observes while building)

    def __init__(self, clip=CLIP, **kwargs):
        self.clip = kr.load_clip(clip)
        self.ref_q_raw = self.clip["q"]
        self.clip_steps = len(self.ref_q_raw)
        super().__init__(max_steps=self.clip_steps + RECOVERY_STEPS, **kwargs)
        self._ctrl_scale = np.full(self.nu, RESIDUAL)
        self._build_reference_bodies()
        size = len(self._observe(np.zeros(self.nu)))
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float64)

    # ---- reference ---------------------------------------------------------
    def ref_q(self, i):
        """Reference joint angles at clip step i (holds, then eases to default)."""
        if i < self.clip_steps:
            return self.ref_q_raw[max(i, 0)]
        mix = min(1.0, (i - self.clip_steps + 1) / BLEND_STEPS)
        return (1 - mix) * self.ref_q_raw[-1] + mix * self.default_pos

    def ref_pelvis(self, i):
        i = min(max(i, 0), self.clip_steps - 1)
        return self.clip["pelvis_pos"][i], self.clip["pelvis_quat"][i]

    def _build_reference_bodies(self):
        """World positions of the tracked bodies for every reference step."""
        data = mujoco.MjData(self.model)
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
               for n in TRACKED]
        self._tracked = ids
        steps = self.clip_steps + RECOVERY_STEPS + 1
        self.ref_xpos = np.zeros((steps, len(ids), 3))
        adr = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        for i in range(steps):
            pos, quat = self.ref_pelvis(i)
            data.qpos[:3], data.qpos[3:7] = pos, quat
            data.qpos[adr] = self.ref_q(i)
            mujoco.mj_kinematics(self.model, data)
            self.ref_xpos[i] = data.xpos[ids]
        self.ref_vel = np.gradient(self.ref_xpos, self.dt, axis=0)
        self._prev_xpos = self.ref_xpos[0].copy()

    # ---- Gymnasium API -----------------------------------------------------
    def _observe(self, last_action):
        rot = self._pelvis_rot()
        heading = yaw_of(rot)
        i = self.t0 + self.steps
        pos, quat = self.ref_pelvis(i + 1)
        rel = rot.T @ quat_to_mat(quat)
        clock = min(i / (self.clip_steps + RECOVERY_STEPS), 1.0) * np.pi   # 0..pi: start != end
        return np.concatenate([
            rot.T @ np.array([0.0, 0.0, -1.0]), [self.data.xpos[self.pelvis][2]],
            self.data.qpos[7:7 + self.nu],
            to_local(self.data.qvel[:3], heading), self.data.qvel[3:6],
            self.data.qvel[6:6 + self.nu],
            self.ref_q(i + 1),
            to_local(pos - self.data.xpos[self.pelvis], heading),
            rel[:, :2].T.flatten(),
            [np.sin(clock), np.cos(clock)],
            last_action]).astype(np.float64)

    def reset(self, seed=None, options=None):
        super(WalkEnv, self).reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.put_ball([*(100.0, 100.0), 0.11])
        start = (options or {}).get("start")
        if start is None:
            start = int(self.np_random.integers(0, self.clip_steps))
        self.t0, self.steps = int(start), 0
        self.max_steps = self.clip_steps + RECOVERY_STEPS - self.t0
        self._start_on_reference()
        self.last_action = np.zeros(self.nu)
        obs = self._observe(self.last_action)
        return obs, {"start": self.t0}

    def _start_on_reference(self):
        pos, quat = self.ref_pelvis(self.t0)
        noise = self.np_random.normal(0, START_NOISE, self.nu)
        self.data.qpos[:3], self.data.qpos[3:7] = pos, quat
        self.data.qpos[7:7 + self.nu] = self.ref_q(self.t0) + noise
        nxt = self.ref_pelvis(self.t0 + 1)[0]
        self.data.qvel[:3] = (nxt - pos) / self.dt
        self.data.qvel[6:6 + self.nu] = (self.ref_q(self.t0 + 1) - self.ref_q(self.t0)) / self.dt
        mujoco.mj_forward(self.model, self.data)
        self._prev_xpos = self.data.xpos[self._tracked].copy()

    def step(self, action):
        self._ctrl_offset = self.ref_q(self.t0 + self.steps + 1)
        return super().step(action)

    # ---- rewards -----------------------------------------------------------
    def _score(self, action):
        i = self.t0 + self.steps
        pelvis = self.data.xpos[self.pelvis]
        ref_pos, ref_quat = self.ref_pelvis(i)
        xpos = self.data.xpos[self._tracked]
        ref_x = self.ref_xpos[min(i, len(self.ref_xpos) - 1)]
        vel = (xpos - self._prev_xpos) / self.dt
        self._prev_xpos = xpos.copy()
        joint_err = self.data.qpos[7:7 + self.nu] - self.ref_q(i)
        body_err = (xpos - pelvis) - (ref_x - ref_x[0])
        vel_err = vel - self.ref_vel[min(i, len(self.ref_vel) - 1)]
        ori_err = rotation_angle(self._pelvis_rot(), quat_to_mat(ref_quat))
        pos_err = float(np.linalg.norm(pelvis - ref_pos))
        reward = (W_JOINT * wr.track(float(np.mean(joint_err ** 2)), SIGMA_JOINT ** 2)
                  + W_BODY * wr.track(float(np.mean(np.sum(body_err ** 2, 1))), SIGMA_BODY ** 2)
                  + W_VEL * wr.track(float(np.mean(np.sum(vel_err ** 2, 1))), SIGMA_VEL ** 2)
                  + W_ANCHOR * wr.track(pos_err ** 2, SIGMA_ANCHOR ** 2)
                  + W_ORI * wr.track(ori_err ** 2, SIGMA_ORI ** 2)
                  - wr.action_rate_penalty(action, self.last_action)
                  - W_SELF_CONTACT * wr.self_contact_penalty(self._self_contact_forces()))
        foot = [TRACKED.index("foot_l"), TRACKED.index("foot_r")]
        foot_err = float(np.abs(xpos[foot, 2] - ref_x[foot, 2]).max())
        fell = bool(abs(pelvis[2] - ref_pos[2]) > MAX_PELVIS_ERROR
                    or ori_err > MAX_ORI_ERROR or foot_err > MAX_FOOT_ERROR
                    or pelvis[2] < 0.5)
        kick = 0 if self.clip["kick_side"] == "l" else 1
        info = {"fell": fell, "joint_error": float(np.mean(np.abs(joint_err))),
                "kick_foot_speed": float(np.linalg.norm(vel[foot[kick]])),
                "ref_foot_speed": float(np.linalg.norm(
                    self.ref_vel[min(i, len(self.ref_vel) - 1)][foot[kick]]))}
        return reward, fell, info
