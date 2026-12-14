"""Bend the scanned A-pose body into the robot's straight standing pose.

Method: skeleton forward kinematics + linear blend skinning (every vertex
follows its bones by the skin weights, so no seams appear).
Arms hang slightly outward (ARM_TILT), legs vertical, feet flat.
"""
import numpy as np

ARM_TILT = np.radians(10.0)
DOWN = np.array([0.0, 0.0, -1.0])
FORWARD = np.array([1.0, 0.0, 0.0])


def unit(v):
    return v / np.linalg.norm(v)


def axis_rotation(axis, angle):
    """Rodrigues rotation matrix about a unit axis."""
    axis = unit(np.asarray(axis, dtype=float))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def rotation_between(a, b):
    """Smallest rotation turning direction a into direction b."""
    a, b = unit(a), unit(b)
    cross = np.cross(a, b)
    if np.linalg.norm(cross) < 1e-9:
        if a @ b > 0:
            return np.eye(3)
        helper = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        return axis_rotation(np.cross(a, helper), np.pi)
    return axis_rotation(cross, np.arccos(np.clip(a @ b, -1, 1)))


def arm_direction(side):
    sign = 1.0 if side == "L" else -1.0
    return np.array([0.0, sign * np.sin(ARM_TILT), -np.cos(ARM_TILT)])


def _limb_rule(bones, name, target_dir, toward):
    """Rule: turn bone `name` so the line to bone `toward` points along target."""
    rest = unit(bones[toward].head - bones[name].head)
    return lambda parent_rot: rotation_between(rest, parent_rot.T @ target_dir)


def build_rules(bones, twist):
    """{bone: rule(parent_rotation) -> local rotation}. `twist` = {side: R}."""
    rules = {}
    for side in ("L", "R"):
        arm = arm_direction(side)
        rules[f"upperarm01.{side}"] = _limb_rule(
            bones, f"upperarm01.{side}", arm, f"lowerarm01.{side}")
        straighten = _limb_rule(bones, f"lowerarm01.{side}", arm,
                                f"wrist.{side}")
        rules[f"lowerarm01.{side}"] = (
            lambda rp, s=straighten, t=twist[side]: rp.T @ t @ rp @ s(rp))
        rules[f"wrist.{side}"] = _limb_rule(bones, f"wrist.{side}", arm,
                                            f"finger3-3.{side}")
        rules[f"upperleg01.{side}"] = _limb_rule(
            bones, f"upperleg01.{side}", DOWN, f"lowerleg01.{side}")
        rules[f"lowerleg01.{side}"] = _limb_rule(
            bones, f"lowerleg01.{side}", DOWN, f"foot.{side}")
        rules[f"foot.{side}"] = lambda rp: rp.T      # keep the sole flat
    return rules


def forward_kinematics(bones, rules):
    """4x4 transform for every bone, parents first."""
    done = {}

    def solve(name):
        if name in done:
            return done[name]
        bone = bones[name]
        parent = solve(bone.parent) if bone.parent else np.eye(4)
        rule = rules.get(name)
        rot = rule(parent[:3, :3]) if rule else np.eye(3)
        local = np.eye(4)
        local[:3, :3] = rot
        local[:3, 3] = bone.head - rot @ bone.head
        done[name] = parent @ local
        return done[name]

    for name in bones:
        solve(name)
    return done


def skin_vertices(verts, weights, transforms):
    """Linear blend skinning of all vertices."""
    out = np.zeros_like(verts)
    total = np.zeros(len(verts))
    for bone, (idx, w) in weights.items():
        if bone not in transforms:
            continue
        m = transforms[bone]
        out[idx] += w[:, None] * (verts[idx] @ m[:3, :3].T + m[:3, 3])
        total[idx] += w
    missing = total < 1e-9
    out[~missing] /= total[~missing, None]
    out[missing] = verts[missing]
    return out


def _twist_for(bones, transforms, side):
    """Rotation about the arm so the thumb faces forward."""
    def head(name):
        m = transforms[name]
        return m[:3, :3] @ bones[name].head + m[:3, 3]

    arm = arm_direction(side)
    across = head(f"finger1-1.{side}") - head(f"finger5-1.{side}")
    across -= (across @ arm) * arm
    want = FORWARD - (FORWARD @ arm) * arm
    angle = np.arctan2(arm @ np.cross(across, want), across @ want)
    return axis_rotation(arm, angle)


def neutral_pose(bones, verts, weights):
    """(posed vertices, posed bone transforms) for the standing pose."""
    flat = {"L": np.eye(3), "R": np.eye(3)}
    first = forward_kinematics(bones, build_rules(bones, flat))
    twist = {s: _twist_for(bones, first, s) for s in ("L", "R")}
    final = forward_kinematics(bones, build_rules(bones, twist))
    return skin_vertices(verts, weights, final), final


def posed_head(bones, transforms, name):
    m = transforms[name]
    return m[:3, :3] @ bones[name].head + m[:3, 3]
