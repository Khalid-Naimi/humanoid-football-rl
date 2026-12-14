"""Cut the posed human into robot segments: which bone, origin."""
import numpy as np

from humanoid_football.human_pose import posed_head

# bone -> segment (side added later). Unlisted bones follow their parent.
BONE_SEGMENT = {
    "root": "pelvis", "spine05": "pelvis", "pelvis": "pelvis",
    "spine04": "torso", "spine03": "torso", "spine02": "torso",
    "spine01": "torso", "clavicle": "torso", "shoulder01": "torso",
    "breast": "torso", "neck01": "head", "upperarm01": "upper_arm",
    "upperarm02": "upper_arm", "lowerarm01": "forearm",
    "lowerarm02": "forearm", "wrist": "hand", "upperleg01": "thigh",
    "upperleg02": "thigh", "lowerleg01": "shank", "lowerleg02": "shank",
    "foot": "foot"}
SIDED = {"upper_arm", "forearm", "hand", "thigh", "shank", "foot", "toe"}
JOINT_BONE = {"pelvis": "upperleg01", "torso": "spine04", "head": "neck01",
              "upper_arm": "upperarm01", "forearm": "lowerarm01",
              "hand": "wrist", "thigh": "upperleg01", "shank": "lowerleg01",
              "foot": "foot"}


def split_side(segment):
    """'thigh_l' -> ('thigh', 'l');  'torso' -> ('torso', '')."""
    if segment[-2:] in ("_l", "_r"):
        return segment[:-2], segment[-1]
    return segment, ""


def segment_of_bone(bones, name):
    """Segment name of a bone (with side), following parents if unlisted."""
    while name is not None:
        base, _, side = name.partition(".")
        stem = "toe" if base.startswith("toe") else base
        seg = "toe" if stem == "toe" else BONE_SEGMENT.get(stem)
        if seg:
            return seg + (f"_{side.lower()}" if seg in SIDED else "")
        name = bones[name].parent
    return "pelvis"


def segment_names(bones):
    return sorted({segment_of_bone(bones, b) for b in bones})


def vertex_segments(bones, weights, count):
    """Segment with the largest total skin weight for every vertex."""
    names = segment_names(bones)
    score = np.zeros((count, len(names)))
    for bone, (idx, w) in weights.items():
        score[idx, names.index(segment_of_bone(bones, bone))] += w
    return np.array(names)[score.argmax(axis=1)]


def segment_origin(bones, transforms, segment):
    """Joint position of a segment's body frame (posed, robot coordinates)."""
    base, side = split_side(segment)
    if base == "toe":
        return np.mean([posed_head(bones, transforms, f"toe{i}-1.{side.upper()}")
                        for i in range(1, 6)], axis=0)
    if base == "pelvis":
        return np.mean([posed_head(bones, transforms, f"upperleg01.{s}")
                        for s in "LR"], axis=0)
    suffix = f".{side.upper()}" if side else ""
    return posed_head(bones, transforms, JOINT_BONE[base] + suffix)
