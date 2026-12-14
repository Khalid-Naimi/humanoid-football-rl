"""Cut the posed human into robot segments: which bone, origin, colour."""
import numpy as np

from humanoid_football.body_mesh import BLACK, EYES, HAIR, RED, SKIN, WHITE
from humanoid_football.body_mesh import Mesh
from humanoid_football.human_pose import posed_head

SHORTS_DROP, SOCK_RISE, SLEEVE_DROP, HAIRLINE = 0.20, 0.20, 0.13, 0.055
LABEL = {SKIN: "skin", RED: "shirt", WHITE: "white", BLACK: "boot",
         HAIR: "hair", EYES: "eyes"}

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


def vertex_segments(bones, weights, count):
    """Segment with the largest total skin weight for every vertex."""
    names = sorted({segment_of_bone(bones, b) for b in bones})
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


def paint_plan(base, ctx):
    """(base colour, ops). Op = (plane normal, offset, from colour, to colour):
    triangles of `from` colour on the positive side of the plane turn `to`."""
    z_up, z_down = (0, 0, 1), (0, 0, -1)
    plans = {
        "pelvis": (WHITE, []),
        "torso": (RED, [(z_up, ctx["neck_z"] - 0.04, RED, SKIN),
                        ((0, 1, 0), 0.10, SKIN, RED),
                        ((0, -1, 0), 0.10, SKIN, RED)]),
        "thigh": (SKIN, [(z_up, ctx["hip_z"] - SHORTS_DROP, SKIN, WHITE)]),
        "shank": (SKIN, [(z_down, -(ctx["ankle_z"] + SOCK_RISE), SKIN, WHITE)]),
        "upper_arm": (SKIN, [(z_up, ctx["shoulder_z"] - SLEEVE_DROP, SKIN, RED)]),
        "head": (SKIN, [(z_up, ctx["head_top"] - HAIRLINE, SKIN, HAIR)]),
        "foot": (BLACK, []), "toe": (BLACK, [])}
    return plans.get(base, (SKIN, []))


def point_colour(segment, point, ctx):
    """Kit colour at a point (same rules as the painted triangles)."""
    colour, ops = paint_plan(split_side(segment)[0], ctx)
    for normal, offset, src, dst in ops:
        if colour == src and np.dot(normal, point) > offset:
            colour = dst
    return colour


def clip_triangle(tri, dist):
    """Cut one triangle by a plane. Returns (positive tris, negative tris)."""
    pos = [i for i in range(3) if dist[i] >= 0]
    lone = pos[0] if len(pos) == 1 else [i for i in range(3) if dist[i] < 0][0]
    b_i, c_i = (lone + 1) % 3, (lone + 2) % 3
    a, b, c = tri[lone], tri[b_i], tri[c_i]
    ab = a + (b - a) * dist[lone] / (dist[lone] - dist[b_i])
    ac = a + (c - a) * dist[lone] / (dist[lone] - dist[c_i])
    small, big = [(a, ab, ac)], [(ab, b, c), (ab, c, ac)]
    return (small, big) if len(pos) == 1 else (big, small)


def clip_soup(soup, normal, offset):
    """Split triangles (n,3,3) by a plane into (positive, negative) soups."""
    dist = soup @ np.asarray(normal, dtype=float) - offset
    whole_pos = (dist >= 0).all(axis=1)
    whole_neg = (dist <= 0).all(axis=1) & ~whole_pos
    pos, neg = [soup[whole_pos]], [soup[whole_neg]]
    for tri, d in zip(soup[~whole_pos & ~whole_neg],
                      dist[~whole_pos & ~whole_neg], strict=True):
        p_tris, n_tris = clip_triangle(tri, d)
        pos.append(np.array(p_tris).reshape(-1, 3, 3))
        neg.append(np.array(n_tris).reshape(-1, 3, 3))
    return np.concatenate(pos), np.concatenate(neg)


def soup_to_mesh(soup, origin, frame):
    """Triangle soup (world) -> indexed Mesh in the segment's local frame."""
    local = (soup.reshape(-1, 3) - origin) @ frame
    uniq, inverse = np.unique(np.round(local, 6), axis=0, return_inverse=True)
    return Mesh(uniq, inverse.reshape(-1, 3))


def paint_segment(soup, segment, ctx):
    """{rgba: triangle soup}: the segment cut into its kit colours."""
    colour, ops = paint_plan(split_side(segment)[0], ctx)
    regions = {colour: soup}
    for normal, offset, src, dst in ops:
        if src not in regions or not len(regions[src]):
            continue
        moved, kept = clip_soup(regions[src], normal, offset)
        regions[src] = kept
        regions[dst] = (np.concatenate([regions[dst], moved])
                        if dst in regions else moved)
    return {c: t for c, t in regions.items() if len(t)}
