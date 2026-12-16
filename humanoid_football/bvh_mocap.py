"""Read LAFAN1 motion capture (BVH files) and pose the skeleton.

LAFAN1 (Ubisoft, CC BY-NC-ND 4.0, kept out of git) is 30 Hz, offsets in cm,
y up, channels Z-Y-X per joint. Output: metres, z up. The result is turned into
the joint names `kick_retarget` already uses for the CMU data.
"""
from dataclasses import dataclass

import numpy as np

CM_TO_M = 0.01
YUP_TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


@dataclass
class Clip:
    names: list
    parent: list
    offset: np.ndarray          # joints x 3, metres, in the parent's frame
    channels: list              # per joint: channel names
    motion: np.ndarray          # frames x all channels
    rate: float


def _tokens(path):
    return [line.split() for line in open(path) if line.strip()]


def read_bvh(path):
    """Parse a BVH file into a Clip."""
    lines = _tokens(path)
    names, parent, offset, channels, stack = [], [], [], [], []
    i = 0
    while lines[i][0] != "MOTION":
        words = lines[i]
        if words[0] in ("ROOT", "JOINT"):
            names.append(words[1])
            parent.append(stack[-1] if stack else -1)
            stack.append(len(names) - 1)
            channels.append([])
            offset.append(None)
        elif words[0] == "End":
            stack.append(-2)                       # end site: ignored
        elif words[0] == "OFFSET" and stack[-1] >= 0:
            offset[stack[-1]] = [float(v) * CM_TO_M for v in words[1:4]]
        elif words[0] == "CHANNELS":
            channels[stack[-1]] = words[2:]
        elif words[0] == "}":
            stack.pop()
        i += 1
    frames = int(lines[i + 1][1])
    rate = 1.0 / float(lines[i + 2][2])
    motion = np.array(lines[i + 3:i + 3 + frames], dtype=float)
    return Clip(names, parent, np.array(offset), channels, motion, rate)


def _rotation(axis, angle):
    """Rotation matrices about x, y or z for an array of angles (radians)."""
    c, s = np.cos(angle), np.sin(angle)
    one, zero = np.ones_like(angle), np.zeros_like(angle)
    rows = {"x": [[one, zero, zero], [zero, c, -s], [zero, s, c]],
            "y": [[c, zero, s], [zero, one, zero], [-s, zero, c]],
            "z": [[c, -s, zero], [s, c, zero], [zero, zero, one]]}[axis]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def _joint_rotation(channels, values):
    """Product of the rotation channels in the order they are listed."""
    out = None
    for name, column in zip(channels, values.T):
        if name.endswith("rotation"):
            rot = _rotation(name[0].lower(), np.radians(column))
            out = rot if out is None else out @ rot
    return out


def joint_positions(clip):
    """World position (frames x 3, metres, z up) of every joint, by name."""
    column, local = 0, {}
    for j, chans in enumerate(clip.channels):
        local[j] = (clip.motion[:, column:column + len(chans)], chans)
        column += len(chans)
    rot, pos, out = {}, {}, {}
    for j, name in enumerate(clip.names):
        values, chans = local[j]
        own = _joint_rotation(chans, values)
        if clip.parent[j] < 0:
            move = np.stack([values[:, chans.index(f"{a}position")] for a in "XYZ"], 1) * CM_TO_M
            rot[j], pos[j] = own, move
        else:
            p = clip.parent[j]
            rot[j] = rot[p] @ own
            pos[j] = pos[p] + np.einsum("fij,j->fi", rot[p], clip.offset[j])
        out[name] = pos[j] @ YUP_TO_ZUP.T
    return out


def cmu_style_joints(pos):
    """Rename LAFAN1 joints to the CMU names the retargeter reads (joint = start of the bone)."""
    joints = {"root": pos["Hips"], "end_lowerback": pos["Spine2"],
              "lowerneck": pos["Neck"], "head": pos["Head"]}
    for side, word in (("l", "Left"), ("r", "Right")):
        joints.update({f"{side}femur": pos[f"{word}UpLeg"], f"{side}tibia": pos[f"{word}Leg"],
                       f"{side}foot": pos[f"{word}Foot"], f"{side}toes": pos[f"{word}Toe"],
                       f"{side}humerus": pos[f"{word}Arm"], f"{side}radius": pos[f"{word}ForeArm"],
                       f"{side}wrist": pos[f"{word}Hand"]})
    return joints
