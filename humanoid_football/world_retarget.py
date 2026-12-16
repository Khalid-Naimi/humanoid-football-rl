"""Retarget a human clip by WORLD positions, so the feet stay on the floor.

`motion_retarget` copies limb directions and then drops the body until its
lowest point touches the floor. When arms and torso are thicker than the human
skeleton, the hands become the lowest point and the feet float 10-20 cm in the
air while rising (found in the Dec 2026 review); a robot cannot copy that.

Here every key joint of the human (hips, knees, ankles, toes, shoulders,
elbows, wrists, head, pelvis) gets a target position in the room, scaled by the
leg length and with the floor set where the human's feet are planted. A damped
least-squares IK over the pelvis (position and tilt) and the 34 joints puts the
robot's bodies on those targets, so planted feet stay planted. Whatever still
sinks into the floor afterwards is lifted out (never pushed down).
"""
import mujoco
import numpy as np

from humanoid_football import bvh_mocap as bm
from humanoid_football import kick_retarget as kr
from humanoid_football import motion_retarget as mr

MOCAP_OF = {"pelvis": "root", "thigh_l": "lfemur", "thigh_r": "rfemur",
            "shank_l": "ltibia", "shank_r": "rtibia", "foot_l": "lfoot", "foot_r": "rfoot",
            "toe_l": "ltoes", "toe_r": "rtoes", "upper_arm_l": "lhumerus",
            "upper_arm_r": "rhumerus", "forearm_l": "lradius", "forearm_r": "rradius",
            "hand_l": "lwrist", "hand_r": "rwrist", "head": "lowerneck"}
IK_BODIES = tuple(MOCAP_OF)
WEIGHT = {"foot_l": 4.0, "foot_r": 4.0, "toe_l": 3.0, "toe_r": 3.0, "hand_l": 2.0, "hand_r": 2.0}
ORIENT_WEIGHT, DAMPING, POSTURE, ITERATIONS = 1.5, 1e-3, 2e-3, 25
LIFT_SMOOTH = 5
PLANTED_PERCENTILE = 5          # the ankle height most of the time on the floor


def lowest_body_point(rig, pos, quat, q):
    """Height of the lowest point of the robot's solid parts in this pose."""
    rig.pose(pos, quat, q)
    return mr.lowest_point(rig, mr.collision_geoms(rig.model))


def lift_above_floor(rig, pos, quat, q):
    """Pelvis position raised just enough that nothing is below the floor (never lowered)."""
    lift = max(0.0, -lowest_body_point(rig, pos, quat, q))
    return pos + np.array([0.0, 0.0, lift])


def solve_world(rig, goals, target_quat, pos, quat, q, iterations=ITERATIONS):
    """(pelvis position, pelvis orientation, joint angles) with every body on its world goal."""
    model, data = rig.model, rig.data
    cols = np.concatenate([np.arange(6), rig.dadr])
    weights = np.concatenate([np.repeat([WEIGHT.get(n, 1.0) for n in IK_BODIES], 3),
                              np.full(3, ORIENT_WEIGHT)])
    pos, quat, q = pos.copy(), quat.copy(), q.copy()
    rest = q.copy()
    for _ in range(iterations):
        rig.pose(pos, quat, q)
        mujoco.mj_comPos(model, data)
        rows, resid = [], []
        for name in IK_BODIES:
            jac = np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, jac, None, rig.body[name])
            rows.append(jac[:, cols])
            resid.append(goals[name] - data.xpos[rig.body[name]])
        turn = np.zeros(3)
        mujoco.mju_subQuat(turn, target_quat, quat)
        orient = np.zeros((3, len(cols)))
        orient[:, 3:6] = np.eye(3)
        jac, resid = np.vstack([*rows, orient]), np.concatenate([*resid, turn])
        lhs = jac.T @ (weights[:, None] * jac) + (DAMPING + POSTURE) * np.eye(len(cols))
        pull = np.concatenate([np.zeros(6), POSTURE * (rest - q)])
        step = np.linalg.solve(lhs, jac.T @ (weights * resid) + pull)
        pos += step[:3]
        mujoco.mju_quatIntegrate(quat, step[3:6], 1.0)
        q = np.clip(q + step[6:], rig.low, rig.high)
        if np.abs(step).max() < 1e-4:
            break
    return pos, quat, q


def _to_robot(joints, scale, fix, floor):
    """Function: human joint position (world, metres) -> robot-size position in the new world."""
    origin = np.array([joints["root"][0][0], joints["root"][0][1], 0.0])

    def convert(point):
        moved = fix @ ((point - origin) * scale)
        return np.array([moved[0], moved[1], (point[2] - floor) * scale])
    return convert


def _frame_goals(joints, i, convert):
    return {name: convert(joints[mocap][i]) for name, mocap in MOCAP_OF.items()}


def _keep_sign(quats):
    """Flip quaternions so neighbours point the same way (needed before interpolating)."""
    for i in range(1, len(quats)):
        if quats[i] @ quats[i - 1] < 0:
            quats[i] = -quats[i]
    return quats


def solve_clip(rig, joints, scale, fix, rot):
    """IK for every frame, warm-started: pelvis positions, orientations and joint angles."""
    floor_ank = np.percentile(np.minimum(joints["lfoot"][:, 2], joints["rfoot"][:, 2]),
                              PLANTED_PERCENTILE)
    convert = _to_robot(joints, scale, fix, floor_ank - kr.FLOOR_SOLE / scale)
    q = rig.default.copy()
    pos_out, quat_out, q_out = [], [], []
    for i in range(len(joints["root"])):
        goals = _frame_goals(joints, i, convert)
        target = kr.matrix_to_quat(fix @ rot[i])
        start = pos_out[-1] if pos_out else goals["pelvis"]
        guess = quat_out[-1] if quat_out else target
        pos, quat, q = solve_world(rig, goals, target, start, guess, q)
        pos_out.append(pos), quat_out.append(quat), q_out.append(q)
    return np.array(pos_out), _keep_sign(np.array(quat_out)), np.array(q_out)


def retarget_world(rig, joints, rate):
    """Joint dict (frames x 3 per name) -> {q, pelvis_pos, pelvis_quat, dt, kind}."""
    all_rot = np.array([kr.pelvis_frame({k: v[i] for k, v in joints.items()})[1]
                        for i in range(len(joints["root"]))])
    fix = mr.heading_fix(all_rot[0])
    leg = float(np.mean(np.linalg.norm(joints["ltibia"] - joints["lfemur"], axis=1)
                        + np.linalg.norm(joints["lfoot"] - joints["ltibia"], axis=1)))
    scale = rig.leg / leg
    pos, quat, q = solve_clip(rig, joints, scale, fix, all_rot)
    angles = kr.smooth(q)
    angles[:, rig.upper] = kr.smooth(q, 5)[:, rig.upper]
    quats = mr.resample(quat, rate)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    pos, angles = mr.resample(pos, rate), mr.resample(angles, rate)
    lift = np.array([max(0.0, -lowest_body_point(rig, p, qt, a))
                     for p, qt, a in zip(pos, quats, angles)])
    pos[:, 2] += np.maximum(lift, kr.smooth(lift[:, None], LIFT_SMOOTH)[:, 0])
    return {"q": angles, "pelvis_pos": pos, "pelvis_quat": quats, "dt": 1.0 / mr.OUT_RATE,
            "kind": mr.lying_kind(fix @ all_rot[0])}


def contact_report(rig, ref):
    """Floor numbers of a retargeted clip: feet clearance and how far parts sink."""
    foot, sink, low = [], [], []
    geoms = mr.collision_geoms(rig.model)
    soles = [g for g in geoms if g in set(rig.foot_geoms)]
    for pos, quat, q in zip(ref["pelvis_pos"], ref["pelvis_quat"], ref["q"]):
        rig.pose(pos, quat, q)
        low.append(mr.lowest_point(rig, geoms))
        foot.append(mr.lowest_point(rig, soles))
        sink.append(max(0.0, -low[-1]))
    return {"foot_clearance_median": float(np.median(foot)),
            "foot_clearance_p90": float(np.percentile(foot, 90)),
            "worst_penetration": float(max(sink))}


def retarget_file(rig, path):
    """Every get-up in one BVH file, retargeted and checked (clips that fail the checks are dropped)."""
    clip = bm.read_bvh(path)
    joints = bm.cmu_style_joints(bm.joint_positions(clip))
    out = []
    for start, end in mr.getup_segments(joints["head"][:, 2], clip.rate):
        ref = retarget_world(rig, {k: v[start:end] for k, v in joints.items()}, clip.rate)
        if mr.check_motion(rig, ref)["ok"]:
            out.append(ref)
    return out
