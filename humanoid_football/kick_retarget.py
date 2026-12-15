"""Turn a CMU motion-capture kick into joint targets for our robot.

Both skeletons are human, so we copy limb DIRECTIONS: for every limb the target
position is the robot's own joint plus the mocap direction times the robot's own
bone length (no stretching). A damped least-squares IK then finds the 34 joint
angles that put the knees, ankles, toes, elbows, wrists and head on those targets.
"""
import mujoco
import numpy as np

from humanoid_football import cmu_mocap as cm

SIDES = ("l", "r")
# robot body -> (parent body, mocap joint of this body, mocap joint of the parent)
CHAIN = {}
for _s in SIDES:
    CHAIN.update({
        f"shank_{_s}": (f"thigh_{_s}", f"{_s}tibia", f"{_s}femur"),
        f"foot_{_s}": (f"shank_{_s}", f"{_s}foot", f"{_s}tibia"),
        f"toe_{_s}": (f"foot_{_s}", f"{_s}toes", f"{_s}foot"),
        f"forearm_{_s}": (f"upper_arm_{_s}", f"{_s}radius", f"{_s}humerus"),
        f"hand_{_s}": (f"forearm_{_s}", f"{_s}wrist", f"{_s}radius")})
CHAIN["head"] = ("pelvis", "lowerneck", "root")
ORDER = ["shank_l", "shank_r", "foot_l", "foot_r", "toe_l", "toe_r",
         "forearm_l", "forearm_r", "hand_l", "hand_r", "head"]
UPPER = ("waist", "neck", "shoulder", "elbow", "forearm", "wrist")
SETTLE_FOOT_Z, SETTLE_SPEED = 0.12, 0.4      # both feet down, pelvis nearly still
DAMPING, POSTURE, ITERATIONS = 1e-3, 0.005, 80
MOCAP_RATE, OUT_RATE = 120, 50
FLOOR_SOLE = 0.079            # ankle height above the floor when standing


class Rig:
    """The robot model with the helpers the IK needs (pelvis fixed at origin)."""

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        self.body = {n: bid(n) for n in ("pelvis", *ORDER, "thigh_l", "thigh_r",
                                         "upper_arm_l", "upper_arm_r")}
        act = model.actuator_trnid[:, 0]
        self.qadr, self.dadr = model.jnt_qposadr[act], model.jnt_dofadr[act]
        self.nq_joints = len(act)
        self.low, self.high = model.jnt_range[act].T
        self.default = np.zeros(self.nq_joints)
        self.length = self._lengths()
        self.leg = self.length["shank_r"] + self.length["foot_r"]
        self.foot_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
                           for n in ("foot_l", "foot_r", "toe_l", "toe_r")]
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                 for i in range(self.nq_joints)]
        self.upper = [i for i, n in enumerate(names) if n.startswith(UPPER)]

    def pose(self, pos, quat, q):
        """Put the robot in a pose (forward kinematics only)."""
        self.data.qpos[:3], self.data.qpos[3:7] = pos, quat
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)

    def lowest_sole(self):
        """Height of the lowest foot-box corner in the current pose."""
        low = np.inf
        for g in self.foot_geoms:
            rot = self.data.geom_xmat[g].reshape(3, 3)
            low = min(low, self.data.geom_xpos[g][2]
                      - np.abs(rot[2]) @ self.model.geom_size[g])
        return float(low)

    def foot_height(self):
        return [float(self.data.xpos[self.body[n]][2]) for n in ("foot_l", "foot_r")]

    def positions(self, q):
        """Body origins in the pelvis frame for joint angles q."""
        self.data.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        base = self.data.xpos[self.body["pelvis"]].copy()
        return {n: self.data.xpos[b] - base for n, b in self.body.items()}

    def _lengths(self):
        pos = self.positions(self.default)
        dist = lambda a, b: float(np.linalg.norm(pos[a] - pos[b]))
        return {n: dist(n, CHAIN[n][0]) for n in ORDER}

    def jacobian(self, name):
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jac, None, self.body[name])
        return jac[:, self.dadr]

    def solve(self, targets, q0):
        """Joint angles that put the chain bodies on their targets.

        targets: body -> (unit direction, parent anchor) built by targets_for.
        Returns (angles, mean position error in metres).
        """
        q = q0.copy()
        for _ in range(ITERATIONS):
            pos = self.positions(q)
            goal = self.goals(targets, pos)
            r = np.concatenate([goal[n] - pos[n] for n in ORDER])
            jac = np.vstack([self.jacobian(n) for n in ORDER])
            lhs = jac.T @ jac + (DAMPING + POSTURE) * np.eye(self.nq_joints)
            step = np.linalg.solve(lhs, jac.T @ r + POSTURE * (self.default - q))
            q = np.clip(q + step, self.low, self.high)
            if np.abs(step).max() < 1e-5:
                break
        pos = self.positions(q)
        goal = self.goals(targets, pos)
        return q, float(np.mean([np.linalg.norm(goal[n] - pos[n]) for n in ORDER]))

    def goals(self, targets, pos):
        """Target position of every chain body, parents first."""
        goal = {}
        for name in ORDER:
            parent = CHAIN[name][0]
            anchor = goal.get(parent, pos[parent])
            goal[name] = anchor + targets[name] * self.length[name]
        return goal


def pelvis_frame(joints):
    """(origin, 3x3 rotation) of the mocap pelvis: x forward, y left, z up."""
    up = joints["end_lowerback"] - joints["root"]
    left = joints["lfemur"] - joints["rfemur"]
    z = up / np.linalg.norm(up)
    x = np.cross(left, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return joints["root"], np.column_stack([x, y, z])


def targets_for(rig, joints):
    """Unit direction of every chain limb in the pelvis frame."""
    origin, rot = pelvis_frame(joints)
    out = {}
    for name, (_, mine, parent) in CHAIN.items():
        v = rot.T @ (joints[mine] - joints[parent])
        out[name] = v / np.linalg.norm(v)
    return out


def solve_clip(rig, skeleton, frames):
    """IK for every mocap frame (warm-started): angles, pelvis poses, ankles."""
    q, q_prev, rot, root, ankle = [], rig.default.copy(), [], [], {"l": [], "r": []}
    for frame in frames:
        joints = cm.joint_positions(skeleton, frame)
        q_prev, _ = rig.solve(targets_for(rig, joints), q_prev)
        origin, matrix = pelvis_frame(joints)
        q.append(q_prev)
        rot.append(matrix)
        root.append(origin)
        for side in SIDES:
            ankle[side].append(joints[f"{side}foot"])
    return (np.array(q), np.array(rot), np.array(root),
            {s: np.array(v) for s, v in ankle.items()})


def smooth(values, width=5):
    """Moving average along time (edges padded), removes mocap jitter."""
    pad = width // 2
    padded = np.concatenate([np.repeat(values[:1], pad, 0), values,
                             np.repeat(values[-1:], pad, 0)])
    kernel = np.ones(width) / width
    return np.stack([np.convolve(padded[:, i], kernel, "valid")
                     for i in range(values.shape[1])], axis=1)


def yaw_to_forward(direction):
    """Rotation about z that turns the horizontal `direction` into +x."""
    angle = -np.arctan2(direction[1], direction[0])
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def resample(values, n_out):
    """Linear interpolation of (frames, k) data from 120 Hz to 50 Hz."""
    t_in = np.arange(len(values)) / MOCAP_RATE
    t_out = np.arange(n_out) / OUT_RATE
    return np.stack([np.interp(t_out, t_in, values[:, i])
                     for i in range(values.shape[1])], axis=1)


def matrix_to_quat(m):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(m).flatten())
    return quat


def kick_side(ankle):
    """The kicking foot is the one that gets fastest (and when it peaks)."""
    speed = {s: np.linalg.norm(np.diff(p, axis=0), axis=1) for s, p in ankle.items()}
    side = max(speed, key=lambda s: speed[s].max())
    return side, int(np.argmax(speed[side]))


def settle_index(foot_z, pelvis_pos, peak, dt):
    """First step after the kick where both feet are down and the pelvis is slow."""
    speed = np.linalg.norm(np.diff(pelvis_pos[:, :2], axis=0), axis=1) / dt
    for i in range(peak + 10, len(speed)):
        if foot_z[i].max() < SETTLE_FOOT_Z and speed[i] < SETTLE_SPEED:
            return i + 1
    return len(pelvis_pos)


def stand_on_floor(rig, pos, quat, q):
    """Pelvis height per step that puts the lowest sole point on the floor,
    and the resulting world foot heights."""
    pos, foot_z = pos.copy(), np.zeros((len(q), 2))
    for i in range(len(q)):
        rig.pose([pos[i][0], pos[i][1], 1.0], quat[i], q[i])
        pos[i][2] = 1.0 - rig.lowest_sole()
        rig.pose(pos[i], quat[i], q[i])
        foot_z[i] = rig.foot_height()
    return pos, foot_z


def retarget_clip(rig, skeleton, frames, start=0, stop=None):
    """Mocap clip -> 50 Hz joint targets and pelvis path for our robot."""
    q, rot, root, ankle = solve_clip(rig, skeleton, frames[start:stop])
    side, peak = kick_side(ankle)
    fix = yaw_to_forward(ankle[side][min(peak + 1, len(q) - 1)] - ankle[side][peak])
    scale = rig.leg / np.linalg.norm(ankle["l"][0] - root[0])
    origin = np.array([root[0][0], root[0][1], 0.0])
    pos = (root - origin) @ fix.T * scale
    n_out = int((len(q) - 1) / MOCAP_RATE * OUT_RATE) + 1
    quats = resample(np.array([matrix_to_quat(fix @ r) for r in rot]), n_out)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    angles = smooth(q)
    angles[:, rig.upper] = smooth(q, 11)[:, rig.upper]       # calmer arms and trunk
    angles = resample(angles, n_out)
    pelvis, foot_z = stand_on_floor(rig, resample(pos, n_out), quats, angles)
    pelvis[:, 2] = smooth(pelvis[:, 2:3], 5)[:, 0]
    return _finish(rig, angles, pelvis, quats, side)


def _finish(rig, q, pelvis, quats, side):
    """Foot paths from the robot itself, cut where the kick has settled."""
    paths = {s: np.zeros((len(q), 3)) for s in SIDES}
    foot_z = np.zeros((len(q), 2))
    for i in range(len(q)):
        rig.pose(pelvis[i], quats[i], q[i])
        for s in SIDES:
            paths[s][i] = rig.data.xpos[rig.body[f"foot_{s}"]]
        foot_z[i] = rig.foot_height()
    speed = np.linalg.norm(np.diff(paths[side], axis=0), axis=1)
    cut = settle_index(foot_z, pelvis, int(np.argmax(speed)), 1.0 / OUT_RATE)
    return {"q": q[:cut], "pelvis_pos": pelvis[:cut], "pelvis_quat": quats[:cut],
            "dt": 1.0 / OUT_RATE, "kick_side": side, "settled": cut < len(q),
            "kick_foot_path": paths[side][:cut],
            "ankle_paths": {s: p[:cut] for s, p in paths.items()}}


def check_clip(rig, ref):
    """Numbers that must be fine before the clip is used for learning."""
    q, dt = ref["q"], ref["dt"]
    margin = 0.02 * (rig.high - rig.low)
    hits = int(((q <= rig.low + margin) | (q >= rig.high - margin)).sum())
    speed = np.linalg.norm(np.diff(ref["kick_foot_path"], axis=0), axis=1) / dt
    below = max(0.0, FLOOR_SOLE - 0.02
                - min(p[:, 2].min() for p in ref["ankle_paths"].values()))
    report = {"joint_limit_hits": hits, "hit_share": hits / q.size,
              "kick_foot_peak_speed": float(speed.max()),
              "max_joint_speed": float(np.abs(np.diff(q, axis=0) / dt).max()),
              "foot_below_floor": float(below), "frames": len(q)}
    report["ok"] = bool(report["hit_share"] < 0.06 and report["max_joint_speed"] < 40
                        and below < 0.03 and report["kick_foot_peak_speed"] >= 4.0)
    return report


FLIP = ("hip_x", "hip_z", "ankle_x", "waist_z", "waist_x", "shoulder_x", "shoulder_z",
        "forearm_z", "wrist_x", "neck_z", "neck_x")      # turn about a forward/up axis


def mirror_clip(rig, ref):
    """Same kick with the other foot: swap left/right, flip roll/yaw angles."""
    names = [mujoco.mj_id2name(rig.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
             for i in range(rig.nq_joints)]
    index = {n: i for i, n in enumerate(names)}
    q = np.zeros_like(ref["q"])
    for n, i in index.items():
        base, side = (n[:-2], n[-2:]) if n[-2:] in ("_l", "_r") else (n, "")
        other = base + {"_l": "_r", "_r": "_l", "": ""}[side]
        q[:, index[other]] = ref["q"][:, i] * (-1 if base in FLIP else 1)
    flip_y = np.array([1.0, -1.0, 1.0])
    quat = ref["pelvis_quat"] * np.array([1.0, -1.0, 1.0, -1.0])    # mirror in y
    swap = {"l": "r", "r": "l"}
    return {**ref, "q": q, "pelvis_pos": ref["pelvis_pos"] * flip_y,
            "pelvis_quat": quat, "kick_side": swap[ref["kick_side"]],
            "kick_foot_path": ref["ankle_paths"][ref["kick_side"]] * flip_y,
            "ankle_paths": {swap[s]: p * flip_y for s, p in ref["ankle_paths"].items()}}


def save_clip(ref, path):
    np.savez(path, q=ref["q"], pelvis_pos=ref["pelvis_pos"],
             pelvis_quat=ref["pelvis_quat"], dt=ref["dt"], kick_side=ref["kick_side"],
             ankle_l=ref["ankle_paths"]["l"], ankle_r=ref["ankle_paths"]["r"])


def load_clip(path):
    d = np.load(path)
    paths = {"l": d["ankle_l"], "r": d["ankle_r"]}
    side = str(d["kick_side"])
    return {"q": d["q"], "pelvis_pos": d["pelvis_pos"], "pelvis_quat": d["pelvis_quat"],
            "dt": float(d["dt"]), "kick_side": side, "ankle_paths": paths,
            "kick_foot_path": paths[side]}
