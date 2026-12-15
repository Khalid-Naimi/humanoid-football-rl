"""Read CMU motion-capture files (ASF skeleton + AMC motion) and pose them.

CMU data may be copied and modified freely (mocap.cs.cmu.edu FAQ). Units: one
ASF length unit is 1/0.45 inch, so metres = unit * 0.056444. Output axes:
x forward, y left, z up (the files are y-up).
"""
import re
from dataclasses import dataclass, field

import numpy as np

METRES_PER_UNIT = (1 / 0.45) * 2.54 / 100
YUP_TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


@dataclass
class Bone:
    name: str
    direction: np.ndarray
    length: float
    axis: np.ndarray            # degrees
    dof: list = field(default_factory=list)


@dataclass
class Skeleton:
    bones: dict
    parent: dict
    children: dict


def rotation(angles_deg):
    """Rotation about x, then y, then z (the ASF 'XYZ' convention)."""
    ax, ay, az = np.radians(angles_deg)
    cx, sx, cy, sy, cz, sz = (np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay),
                              np.cos(az), np.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _blocks(text, start, end):
    body = text.split(start, 1)[1].split(end, 1)[0] if end else text.split(start, 1)[1]
    return re.findall(r"begin(.*?)end", body, re.S)


def _bone(block):
    name = re.search(r"name\s+(\S+)", block).group(1)
    numbers = lambda key: np.array(
        re.search(rf"{key}\s+([-\d.e+ ]+)", block).group(1).split()[:3], float)
    dof = re.search(r"dof\s+([a-z ]+)", block)
    return Bone(name, numbers("direction"),
                float(re.search(r"length\s+([-\d.e+]+)", block).group(1)) * METRES_PER_UNIT,
                numbers("axis"), dof.group(1).split() if dof else [])


def read_asf(path):
    text = open(path).read()
    bones = {b.name: b for b in map(_bone, _blocks(text, ":bonedata", ":hierarchy"))}
    parent, children = {}, {}
    for block in _blocks(text, ":hierarchy", None):
        for line in block.strip().splitlines():
            names = line.split()
            children[names[0]] = names[1:]
            parent.update({child: names[0] for child in names[1:]})
    return Skeleton(bones, parent, children)


def read_amc(path):
    """List of frames; each frame maps bone name -> list of numbers."""
    frames, current = [], None
    for line in open(path):
        line = line.strip()
        if not line or line[0] in "#:":
            continue
        if re.fullmatch(r"\d+", line):
            current = {}
            frames.append(current)
        elif current is not None:
            name, *values = line.split()
            current[name] = [float(v) for v in values]
    return frames


def _pose_rotation(bone, values):
    angles = dict(zip(bone.dof, values))
    c = rotation(bone.axis)
    m = rotation([angles.get("rx", 0.0), angles.get("ry", 0.0), angles.get("rz", 0.0)])
    return c @ m @ c.T


def joint_positions(skeleton, frame):
    """Position (metres, z up) of every bone's start joint, plus bone ends.

    Keys: bone names (their start joint); 'root'; and each bone's end under
    the name of the bone's last descendant when it has no child: here the end
    of every bone is also stored as 'end_<bone>'.
    """
    root = frame["root"]
    origin = np.array(root[:3]) * METRES_PER_UNIT
    c = rotation(root[3:6])
    positions = {"root": YUP_TO_ZUP @ origin}
    pose = {"root": c}
    stack = [("root", origin)]
    while stack:
        name, start = stack.pop()
        for child in skeleton.children.get(name, []):
            bone = skeleton.bones[child]
            pose[child] = pose[name] @ _pose_rotation(bone, frame.get(child, []))
            parent_end = start if name == "root" else start + (
                pose[name] @ skeleton.bones[name].direction) * skeleton.bones[name].length
            positions[child] = YUP_TO_ZUP @ parent_end
            positions["end_" + child] = YUP_TO_ZUP @ (
                parent_end + (pose[child] @ bone.direction) * bone.length)
            stack.append((child, parent_end))
    return _with_named_ends(positions)


def _with_named_ends(positions):
    """Joints by body-part name: ankle = foot start, toe tip = end of toes."""
    named = dict(positions)
    for side in "lr":
        named[f"{side}foot"] = positions[f"{side}foot"]
        named[f"{side}toe"] = positions[f"{side}toes"]
    named["head"] = positions["end_head"]
    return named


def foot_paths(skeleton, frames):
    """Ankle path (frames x 3, metres) for each side."""
    out = {}
    for side in "lr":
        out[side] = np.array([joint_positions(skeleton, f)[f"{side}foot"]
                              for f in frames])
    return out


def peak_speed(path, rate):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).max() * rate)
