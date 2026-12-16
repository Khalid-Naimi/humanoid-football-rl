"""Turn LAFAN1 clips (get-up, run, jump ...) into joint targets and a body path for our robot.

Same method as the kick (`kick_retarget`): copy limb directions, never stretch
bones, damped IK for the 34 joints. Different from the kick: nothing about a
kicking foot, the whole body (not only the feet) is put on the floor, and a clip
may start lying down.
"""
import mujoco
import numpy as np

from humanoid_football import kick_retarget as kr

OUT_RATE = kr.OUT_RATE
STAND_HEAD, LYING_HEAD = 1.35, 0.5      # human head heights (m): upright / on the ground
HOLD_AFTER = 0.6                        # s of standing kept after the get-up
MIN_LYING = 0.4                         # s on the ground to count as a fall
BOX, SPHERE, CAPSULE, ELLIPSOID, CYLINDER = 6, 2, 3, 4, 5


def getup_segments(head_z, rate):
    """(start, end) frames of every lie-down-then-stand-up in a clip."""
    lying = np.asarray(head_z) < LYING_HEAD
    edges = np.diff(np.concatenate([[0], lying.astype(int), [0]]))
    out = []
    for start, stop in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if stop - start < MIN_LYING * rate:
            continue
        up = np.where(np.asarray(head_z)[stop:] > STAND_HEAD)[0]
        if len(up) == 0:
            continue
        end = stop + int(up[0]) + int(HOLD_AFTER * rate)
        if end <= len(head_z):
            out.append((int(start), int(end)))
    return out


def lying_kind(rot):
    """'back', 'front' or 'side' from the pelvis frame (columns x forward, y left, z up)."""
    forward_up, left_up = rot[2, 0], rot[2, 1]
    if abs(left_up) > 0.6:
        return "side"
    return "back" if forward_up > 0 else "front"


def extent_below(model, data, geom):
    """How far a collision geom reaches below its centre."""
    rot, size = data.geom_xmat[geom].reshape(3, 3), model.geom_size[geom]
    kind, c = model.geom_type[geom], abs(data.geom_xmat[geom][8])
    if kind == SPHERE:
        return size[0]
    if kind == CAPSULE:
        return size[0] + size[1] * c
    if kind == CYLINDER:
        return size[0] * np.sqrt(max(0.0, 1.0 - c * c)) + size[1] * c
    return float(np.abs(rot[2]) @ size)          # box, ellipsoid (an upper bound)


def collision_geoms(model):
    """The robot's own solid geoms (not goals, ball, floor or skin)."""
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return [g for g in range(model.ngeom)
            if model.geom_contype[g] > 0
            and model.body_rootid[model.geom_bodyid[g]] == model.body_rootid[pelvis]]


def lowest_point(rig, geoms):
    """Height of the lowest point of the robot in the current pose."""
    model, data = rig.model, rig.data
    return min(float(data.geom_xpos[g][2]) - extent_below(model, data, g) for g in geoms)


def stand_on_floor(rig, pos, quat, q):
    """Pelvis height per step so the lowest body part just touches the floor."""
    geoms, pos = collision_geoms(rig.model), pos.copy()
    for i in range(len(q)):
        rig.pose([pos[i][0], pos[i][1], 1.0], quat[i], q[i])
        pos[i][2] = 1.0 - lowest_point(rig, geoms)
    return pos


def solve_frames(rig, joints):
    """IK for every frame of {name: frames x 3} joints (warm-started)."""
    n = len(joints["root"])
    q, q_prev, rot, root = np.zeros((n, rig.nq_joints)), rig.default.copy(), [], []
    for i in range(n):
        frame = {k: v[i] for k, v in joints.items()}
        q_prev, _ = rig.solve(kr.targets_for(rig, frame), q_prev)
        origin, matrix = kr.pelvis_frame(frame)
        q[i] = q_prev
        rot.append(matrix)
        root.append(origin)
    return q, np.array(rot), np.array(root)


def heading_fix(rot0):
    """Rotation about z that turns the pelvis' left side to world +y at the first frame."""
    left = rot0[:, 1]
    return kr.yaw_to_forward(np.array([left[1], -left[0], 0.0]))


def resample(values, rate):
    """Linear interpolation of (frames, k) data from the clip rate to 50 Hz."""
    n_out = int((len(values) - 1) / rate * OUT_RATE) + 1
    t_in, t_out = np.arange(len(values)) / rate, np.arange(n_out) / OUT_RATE
    return np.stack([np.interp(t_out, t_in, values[:, i]) for i in range(values.shape[1])], 1)


def retarget_motion(rig, joints, rate):
    """Joint dict (frames x 3 per name) -> {q, pelvis_pos, pelvis_quat, dt, kind}."""
    q, rot, root = solve_frames(rig, joints)
    fix = heading_fix(rot[0])
    mocap_leg = float(np.mean(np.linalg.norm(joints["ltibia"] - joints["lfemur"], axis=1)
                              + np.linalg.norm(joints["lfoot"] - joints["ltibia"], axis=1)))
    scale = rig.leg / mocap_leg
    pos = (root - np.array([root[0][0], root[0][1], 0.0])) @ fix.T * scale
    quats = resample(np.array([kr.matrix_to_quat(fix @ r) for r in rot]), rate)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    angles = kr.smooth(q)
    angles[:, rig.upper] = kr.smooth(q, 5)[:, rig.upper]
    pelvis = stand_on_floor(rig, resample(pos, rate), quats, resample(angles, rate))
    return {"q": resample(angles, rate), "pelvis_pos": pelvis, "pelvis_quat": quats,
            "dt": 1.0 / OUT_RATE, "kind": lying_kind(fix @ rot[0])}


def check_motion(rig, ref):
    """Numbers that must be fine before the clip is used for learning."""
    q, dt = ref["q"], ref["dt"]
    margin = 0.02 * (rig.high - rig.low)
    hits = int(((q <= rig.low + margin) | (q >= rig.high - margin)).sum())
    speed = float(np.abs(np.diff(q, axis=0) / dt).max())
    report = {"hit_share": hits / q.size, "max_joint_speed": speed, "frames": len(q),
              "final_height": float(ref["pelvis_pos"][-1][2])}
    report["ok"] = bool(report["hit_share"] < 0.06 and speed < 40)
    return report


def mirror_motion(rig, ref):
    """The same motion left <-> right (swap sides, flip roll and yaw angles)."""
    names = [mujoco.mj_id2name(rig.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
             for i in range(rig.nq_joints)]
    index = {n: i for i, n in enumerate(names)}
    q = np.zeros_like(ref["q"])
    for n, i in index.items():
        base, side = (n[:-2], n[-2:]) if n[-2:] in ("_l", "_r") else (n, "")
        other = base + {"_l": "_r", "_r": "_l", "": ""}[side]
        q[:, index[other]] = ref["q"][:, i] * (-1 if base in kr.FLIP else 1)
    return {**ref, "q": q, "pelvis_pos": ref["pelvis_pos"] * np.array([1.0, -1.0, 1.0]),
            "pelvis_quat": ref["pelvis_quat"] * np.array([1.0, -1.0, 1.0, -1.0]),
            "kind": ref["kind"] if ref["kind"] != "side" else "side"}


def save_motions(motions, path):
    """All clips in one file: arrays joined, `starts` marks where each begins."""
    lengths = np.array([len(m["q"]) for m in motions])
    np.savez(path, q=np.concatenate([m["q"] for m in motions]),
             pelvis_pos=np.concatenate([m["pelvis_pos"] for m in motions]),
             pelvis_quat=np.concatenate([m["pelvis_quat"] for m in motions]),
             starts=np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths=lengths,
             kinds=np.array([m["kind"] for m in motions]), dt=OUT_RATE and 1.0 / OUT_RATE)


def load_motions(path):
    d = np.load(path)
    out = []
    for start, length, kind in zip(d["starts"], d["lengths"], d["kinds"]):
        s = slice(int(start), int(start + length))
        out.append({"q": d["q"][s], "pelvis_pos": d["pelvis_pos"][s],
                    "pelvis_quat": d["pelvis_quat"][s], "dt": float(d["dt"]), "kind": str(kind)})
    return out
