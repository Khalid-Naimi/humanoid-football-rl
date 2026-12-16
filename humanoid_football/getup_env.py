"""Get up from the ground (back, front, side or tumbled) and stay standing.

The robot is dropped in a random lying pose and must stand (see
`getup_rewards.is_standing`) and stay up for 2 s; that ends the episode as a
success. Unlike the walker, an action of +1 / -1 reaches the joint's upper /
lower limit (getting up needs deep tucks); smoothness is paid for by the rewards.
Half of the episodes get an upward help force on the pelvis that works only
near upright (HoST's force curriculum, simplified), the other half get none.
"""
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_football import getup_curriculum as cur
from humanoid_football import getup_rewards as gr
from humanoid_football import motion_retarget as mr
from humanoid_football.walk_env import FAR_AWAY, WalkEnv
from humanoid_football.walk_pose import kind

REF_PATH = Path(__file__).resolve().parent.parent / "assets" / "getup_ref.npz"   # git-ignored (LAFAN1 licence)
EPISODE_STEPS = 400             # 8 s at 50 Hz
FIRST_STAND_HOLD = 10           # 0.2 s on his feet counts as 'up' for the speed bonus
HOLD_STEPS = 100                # 2 s standing = success
SETTLE_STEPS = 60               # 1.2 s of falling and settling before the episode
MODES = ("back", "front", "side", "random", "stand", "squat")
MODE_WEIGHTS = (0.25, 0.25, 0.15, 0.10, 0.05, 0.20)
# squat start (reverse curriculum: the last part of a get-up is learnt first)
SQUAT_HIP, SQUAT_KNEE, SQUAT_PITCH, SQUAT_Z, SQUAT_NOISE = -1.6, 2.0, 0.5, 0.55, 0.05
SQUAT_SETTLE_STEPS = 20          # short: the squat is a start, not a rest pose
JOINT_NOISE = 0.25              # rad, random limb positions of the fallen pose
DROP_HEIGHT = {"back": 0.45, "front": 0.45, "side": 0.45, "random": 1.15}
NECK_REACH = 0.3                # rad: the head may only nod a little (full range looked demonic)
BODIES = ("head",)


def axis_angle_quat(axis, angle):
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, np.asarray(axis, dtype=np.float64), angle)
    return quat


def multiply(first, second):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, first, second)
    return out


def lying_orientation(mode, rng):
    """Random orientation (quaternion) of the pelvis for a lying start."""
    yaw = axis_angle_quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
    if mode == "random":
        quat = rng.normal(size=4)
        return multiply(yaw, quat / np.linalg.norm(quat))
    if mode == "back":
        base = axis_angle_quat([0, 1, 0], -np.pi / 2)     # chest faces the sky
    elif mode == "front":
        base = axis_angle_quat([0, 1, 0], np.pi / 2)
    else:
        base = axis_angle_quat([1, 0, 0], rng.choice([-1.0, 1.0]) * np.pi / 2)
    wobble = axis_angle_quat(rng.normal(size=3), rng.normal(0.0, 0.3))
    return multiply(multiply(yaw, base), wobble)


class GetUpEnv(WalkEnv):
    """Observation = body state, head height, feet contact, last action."""

    assist = 0.0                # help level of this episode (share of body weight)
    held = 0                    # steps in a row spent standing
    _ready = False              # True once WalkEnv has built feet/floor ids
    _bid = None
    first_stand_step = None     # step at which he first stood for 0.2 s (None until then)
    _ref = None                 # (motion, start frame) when this episode starts from a human pose
    mimic_scale = 1.0           # how much the copy-the-human reward counts
    mimic_group = False         # report the copy reward as its own group (own critic)
    episode_steps = EPISODE_STEPS
    _mode = None                # kind of start of this episode

    def __init__(self, ref_path=REF_PATH, **kwargs):
        super().__init__(max_steps=self.episode_steps, **kwargs)
        self._refs = mr.load_motions(ref_path) if ref_path and Path(ref_path).exists() else []
        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_offset = np.clip(self.default_pos, low, high)
        self._reach_up, self._reach_down = high - self._ctrl_offset, self._ctrl_offset - low
        neck = np.array([kind(n).startswith("neck") for n in self._names])
        self._reach_up[neck] = np.minimum(self._reach_up[neck], NECK_REACH)     # no head whipping
        self._reach_down[neck] = np.minimum(self._reach_down[neck], NECK_REACH)
        self._mass = float(self.model.body_subtreemass[self.pelvis])
        self._difficulty = cur.Difficulty()
        self._ready = True
        size = len(self._observe(np.zeros(self.nu)))
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float64)

    def _ctrl_target(self, action):
        """+1 reaches the upper joint limit, -1 the lower one, 0 the default pose
        (the old symmetric scale left knees and hips unable to tuck: Opus review)."""
        return self._ctrl_offset + np.where(action > 0, action * self._reach_up,
                                            action * self._reach_down)

    def _body(self, name):
        if self._bid is None:
            self._bid = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                         for n in BODIES}
        return self._bid[name]

    # ---- Gymnasium API -----------------------------------------------------
    def _observe(self, last_action):
        rot = self._pelvis_rot()
        data = self.data
        contacts = (np.array(self._feet_on_ground(), dtype=float)
                    if self._ready else np.zeros(2))
        return np.concatenate([
            rot.T @ np.array([0.0, 0.0, -1.0]),
            [data.xpos[self.pelvis][2], data.xpos[self._body("head")][2]],
            data.qpos[7:7 + self.nu],
            rot.T @ data.qvel[:3], data.qvel[3:6],
            data.qvel[6:6 + self.nu],
            contacts, last_action]).astype(np.float64)

    def reset(self, seed=None, options=None):
        self._record_try()
        super(WalkEnv, self).reset(seed=seed)
        options = options or {}
        self.put_ball([*FAR_AWAY, 0.11])
        mode = options.get("mode") or self._pick_mode()
        self._mode = mode
        self.assist = self._sample_assist(options)
        self._ref = None
        if mode == "ref":
            self._start_from_reference()
        elif mode == "stand":
            self._start_in_default_pose()
        elif mode == "squat":
            self._start_squatting()
        else:
            self._drop_fallen(mode)
        self.steps, self.held = 0, 0
        self.first_stand_step = None
        self.last_action = np.zeros(self.nu)
        return self._observe(self.last_action), {"mode": mode}

    def _record_try(self):
        """Judge the try that just ended for the difficulty counter."""
        if self._ref is not None and self.steps > 0:
            self._difficulty.record(self.first_stand_step is not None)

    def _sample_assist(self, options):
        """Help level of the new episode (the gate asks for none)."""
        if "assist" in options:
            return float(options["assist"])
        return gr.sample_assist(self.np_random)

    def _help_force(self, pelvis_z):
        """Upward help (N) on the pelvis this step."""
        return max(gr.assist_force(self.assist, self._mass, self._upright(), pelvis_z),
                   cur.lift_force(self.assist, self._difficulty.value, self._mass, pelvis_z))

    def _pick_mode(self):
        """Random start kind: a real human get-up pose part of the time, else the usual mix."""
        if self._refs and self.np_random.random() < gr.REF_START_CHANCE:
            return "ref"
        return str(self.np_random.choice(MODES, p=MODE_WEIGHTS))

    def _start_from_reference(self):
        """Reference state initialisation: any pose along a real human get-up."""
        rng, data = self.np_random, self.data
        motion = self._refs[int(rng.integers(len(self._refs)))]
        first, last = cur.ref_start_range(len(motion["q"]), self._difficulty.value,
                                          rng.random() < cur.FULL_RANGE_CHANCE)
        index = int(rng.integers(first, last))
        self._ref = (motion, index)
        yaw = axis_angle_quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
        data.qpos[:2] = 0.0
        data.qpos[2] = motion["pelvis_pos"][index][2] + 0.01
        data.qpos[3:7] = multiply(yaw, motion["pelvis_quat"][index])
        data.qpos[7:7 + self.nu] = np.clip(motion["q"][index], self._ctrl_low, self._ctrl_high)
        data.qvel[:] = 0.0
        data.ctrl[:] = data.qpos[7:7 + self.nu]
        mujoco.mj_forward(self.model, data)

    def _ref_frame(self):
        """The human pose this step should be at (the last one once the clip is over)."""
        motion, start = self._ref
        i = min(start + self.steps, len(motion["q"]) - 1)
        return {"q": motion["q"][i], "z": motion["pelvis_pos"][i][2], "quat": motion["pelvis_quat"][i]}

    @staticmethod
    def _ref_down(quat):
        """Which way is down, seen from a pelvis with this orientation."""
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        return mat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def _clip_errors(self, rot):
        """(joint error mean-square rad, height error m, tilt error) against the human pose now."""
        goal = self._ref_frame()
        down_goal = self._ref_down(goal["quat"])
        joint_err = float(np.mean((self.data.qpos[7:7 + self.nu] - goal["q"]) ** 2))
        down_err = float(np.sum((rot.T @ np.array([0.0, 0.0, -1.0]) - down_goal) ** 2))
        return joint_err, float(self.data.xpos[self.pelvis][2] - goal["z"]), down_err

    def _mimic(self, rot):
        """Reward for being where the human was at this moment of the get-up."""
        return self.mimic_scale * gr.mimic_reward(*self._clip_errors(rot))

    def _start_squatting(self):
        """Deep squat leaning forward, held for a moment: a get-up already half done."""
        rng, data = self.np_random, self.data
        hip = SQUAT_HIP + rng.normal(0.0, SQUAT_NOISE)      # same on both legs
        knee = SQUAT_KNEE + rng.normal(0.0, SQUAT_NOISE)
        angle = {"hip_y": hip, "knee_y": knee, "ankle_y": -(hip + knee)}
        pose = np.array([angle.get(kind(n), d) for n, d in zip(self._names, self.default_pos)])
        pose = np.clip(pose, self._ctrl_low, self._ctrl_high)
        data.qpos[:2], data.qpos[2] = 0.0, SQUAT_Z
        yaw = axis_angle_quat([0, 0, 1], rng.uniform(-np.pi, np.pi))
        data.qpos[3:7] = multiply(yaw, axis_angle_quat([0, 1, 0], SQUAT_PITCH))
        data.qvel[:] = 0.0
        data.qpos[7:7 + self.nu] = pose
        data.ctrl[:] = pose
        mujoco.mj_forward(self.model, data)
        for _ in range(SQUAT_SETTLE_STEPS * self.frame_skip):
            mujoco.mj_step(self.model, data)

    def _drop_fallen(self, mode):
        """Drop the robot in a random lying pose and let it settle on the floor."""
        rng, data = self.np_random, self.data
        data.qpos[:2] = 0.0
        data.qpos[2] = DROP_HEIGHT[mode]
        data.qpos[3:7] = lying_orientation(mode, rng)
        pose = np.clip(self.default_pos + rng.normal(0.0, JOINT_NOISE, self.nu),
                       self._ctrl_low, self._ctrl_high)
        data.qpos[7:7 + self.nu] = pose
        data.ctrl[:] = pose
        mujoco.mj_forward(self.model, data)
        for _ in range(SETTLE_STEPS * self.frame_skip):
            mujoco.mj_step(self.model, data)

    def step(self, action):
        pelvis_z = self.data.xpos[self.pelvis][2]
        self.data.xfrc_applied[self.pelvis, 2] = self._help_force(pelvis_z)
        obs, reward, terminated, truncated, info = super().step(action)
        if info["success"]:
            truncated = True
        return obs, reward, terminated, bool(truncated), info

    # ---- rewards -----------------------------------------------------------
    def _score(self, action):
        data = self.data
        pelvis_z = data.xpos[self.pelvis][2]
        head_z = data.xpos[self._body("head")][2]
        upright = self._upright()
        standing = gr.is_standing(pelvis_z, head_z, upright)
        self.held = self.held + 1 if standing else 0
        feet_xy = np.mean([data.xpos[b][:2] for b in self._foot_bodies], axis=0)
        pose_err = float(np.mean((data.qpos[7:7 + self.nu] - self.default_pos) ** 2))
        rot = self._pelvis_rot()
        limit = np.maximum(self.model.actuator_forcerange[:, 1], 1e-8)
        effort = float(np.mean((data.actuator_force / limit) ** 2))
        diff = np.asarray(action) - np.asarray(self.last_action)
        task = gr.height_reward(pelvis_z, head_z) + gr.upright_reward(upright)
        style = gr.support_reward(pelvis_z, data.xpos[self.pelvis][:2], feet_xy)
        smooth = -(gr.ACTION_RATE_WEIGHT * float(np.sum(diff ** 2))
                   + gr.SELF_CONTACT_WEIGHT * self._self_contact_count()
                   + gr.EFFORT_WEIGHT * effort)
        after = gr.post_standing_reward(standing, rot.T @ data.qvel[:3], data.qvel[3:6], pose_err)
        info = {"fell": False, "standing": standing, "held": self.held,
                "success": self.held >= HOLD_STEPS, "pelvis_z": float(pelvis_z),
                "head_z": float(head_z), "upright": upright}
        bonus, cost = self._speed_terms()
        task += bonus - cost
        info["time_cost"] = cost
        info["difficulty"] = self._difficulty.value
        copy = 0.0
        if self._ref is not None:
            info["mimic"] = copy = self._mimic(rot)
        if not self.mimic_group:
            task, copy = task + copy, None
        groups = np.array([task, style, smooth, after] + ([] if copy is None else [copy]))
        info["group_rewards"] = groups
        reward = float(groups.sum())
        return reward, False, info

    def _speed_terms(self):
        """(bonus, cost): a time cost each step until up, one bonus the first time he stands."""
        if self.first_stand_step is not None:
            return 0.0, 0.0
        if self.held >= FIRST_STAND_HOLD:
            self.first_stand_step = self.steps
            return gr.stand_bonus(self.steps), 0.0
        return 0.0, gr.TIME_COST
