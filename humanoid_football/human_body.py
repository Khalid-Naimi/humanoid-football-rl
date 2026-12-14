"""The robot's human body: joint origins, hidden colliders and display skins.

Built once from the MakeHuman mesh (see human_load.py) and cached.
"""
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from humanoid_football.human_load import assets_available, load_human
from humanoid_football.human_pose import ARM_TILT, axis_rotation, neutral_pose
from humanoid_football.human_segments import (segment_names, segment_of_bone,
                                              segment_origin, split_side,
                                              vertex_segments)
from humanoid_football.human_skin import (Source, build_layers,
                                          segment_weights, vertex_normals)

ARM_SEGMENTS = ("upper_arm", "forearm", "hand")
LIMB_CHILD = {"thigh": "shank", "shank": "foot", "upper_arm": "forearm",
              "forearm": "hand"}
FIT = {"torso": 0.85, "pelvis": 0.9, "hand": 0.9, "foot": 1.0, "toe": 1.0}


@dataclass
class HumanBody:
    """Everything the robot needs from the human mesh (robot coordinates)."""
    origin: dict = field(default_factory=dict)      # segment -> joint position
    frame: dict = field(default_factory=dict)       # segment -> 3x3 rotation
    collider: dict = field(default_factory=dict)    # segment -> geom spec
    layers: list = field(default_factory=list)      # skinned display layers
    names: list = field(default_factory=list)       # segment order of the weights


def segment_frame(segment):
    """Arms are tilted outward, so their body frames are tilted too."""
    base, side = split_side(segment)
    if base in ARM_SEGMENTS:
        return axis_rotation([1, 0, 0], ARM_TILT if side == "l" else -ARM_TILT)
    return np.eye(3)


def face_segments(quads, vertex_seg):
    """Segment of each quad = the most common segment among its corners."""
    return np.array([Counter(vertex_seg[q]).most_common(1)[0][0] for q in quads])


def to_triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def box_collider(points, shrink):
    low, high = np.percentile(points, [3, 97], axis=0)
    centre, half = (low + high) / 2, (high - low) / 2 * shrink
    if shrink == 1.0:                      # feet: keep the true sole height
        low, high = points.min(axis=0), points.max(axis=0)
        centre, half = (low + high) / 2, (high - low) / 2
    return {"type": "box", "pos": centre, "size": half}


def ellipsoid_collider(points, shrink):
    low, high = np.percentile(points, [5, 95], axis=0)
    return {"type": "ellipsoid", "pos": (low + high) / 2,
            "size": (high - low) / 2 * shrink}


def head_collider(points):
    skull = points[points[:, 2] > 0.08]
    low, high = np.percentile(skull, [5, 95], axis=0)
    radius = 0.5 * (high[1] - low[1]) * 0.95
    top = skull[:, 2].max()
    return {"type": "sphere", "pos": np.array([0.0, 0.0, top - radius]),
            "size": np.array([radius])}


def capsule_collider(points, end):
    """Capsule along the line origin -> end, radius from the mid-limb surface."""
    length = np.linalg.norm(end)
    axis = end / length
    along = points @ axis / length
    radial = np.linalg.norm(points - np.outer(along * length, axis), axis=1)
    mid = (along > 0.2) & (along < 0.8)
    return {"type": "capsule", "fromto": np.concatenate([end * 0.05, end * 0.95]),
            "size": np.array([np.percentile(radial[mid], 60)])}


def build_collider(base, points, child_local):
    if base in LIMB_CHILD:
        return capsule_collider(points, child_local)
    if base == "head":
        return head_collider(points)
    if base in ("torso", "pelvis"):
        return ellipsoid_collider(points, FIT[base])
    return box_collider(points, FIT[base])


def make_context(body, head_top):
    return {"neck_z": body.origin["head"][2], "hip_z": body.origin["pelvis"][2],
            "ankle_z": body.origin["foot_l"][2],
            "knee_z": body.origin["shank_l"][2],
            "neck_x": body.origin["head"][0],
            "head_top": head_top,
            "arm_origin": {s: body.origin[f"upper_arm_{s}"] for s in "lr"},
            "arm_tip": {s: body.origin[f"forearm_{s}"] for s in "lr"}}


def make_source(posed, quads, bones, weights, vseg):
    """Posed points with triangles, normals and per-segment skin weights."""
    names = segment_names(bones)
    tris = to_triangles(quads)
    blend = segment_weights(bones, weights, len(posed), names, segment_of_bone)
    empty = blend.sum(axis=1) < 1e-6
    blend[empty, [names.index(s) for s in vseg[empty]]] = 1.0
    blend /= blend.sum(axis=1, keepdims=True)
    return Source(posed, tris, vertex_normals(posed, tris), vseg, blend, names)


def build_human_body():
    if not assets_available():
        raise FileNotFoundError(
            "Human mesh missing. Run: python scripts/fetch_human_mesh.py")
    verts, quads, bones, weights = load_human()
    posed, transforms = neutral_pose(bones, verts, weights)
    lift = -posed[np.unique(quads)][:, 2].min()          # soles on the floor
    posed[:, 2] += lift
    lift_vec = np.array([0.0, 0.0, lift])
    vseg = vertex_segments(bones, weights, len(verts))
    fseg = face_segments(quads, vseg)
    body = HumanBody()
    for seg in sorted(set(fseg)):
        body.origin[seg] = segment_origin(bones, transforms, seg) + lift_vec
        body.frame[seg] = segment_frame(seg)
    head_top = posed[np.unique(quads[fseg == "head"])][:, 2].max()
    ctx = make_context(body, head_top)
    local_all = {s: (posed - body.origin[s]) @ body.frame[s] for s in body.origin}
    for seg in body.origin:
        fill_segment(body, seg, quads[fseg == seg], local_all[seg])
    source = make_source(posed, quads, bones, weights, vseg)
    body.names = source.names
    body.layers = build_layers(source, ctx)
    return body


def fill_segment(body, seg, seg_quads, local):
    """Hidden physics shape of one segment, fitted to the mesh."""
    base, side = split_side(seg)
    points = local[np.unique(seg_quads)]
    child = LIMB_CHILD.get(base)
    child_local = None
    if child:
        child_seg = child + (f"_{side}" if side else "")
        child_local = (body.origin[child_seg] - body.origin[seg]) @ body.frame[seg]
    body.collider[seg] = build_collider(base, points, child_local)


@lru_cache(maxsize=1)
def human_body():
    return build_human_body()
