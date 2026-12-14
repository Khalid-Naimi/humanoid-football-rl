"""Smooth skinned body for display: the skin and the kit as stretchy layers.

Every layer shares the MakeHuman skin weights, so the whole body bends
smoothly at the joints (MuJoCo <skin>) instead of rigid parts with gaps.
Clothes are loose shells pushed out from the skin, so shorts can be baggy.
Display only: nothing here touches the physics.
"""
from dataclasses import dataclass, field

import numpy as np


RED, WHITE = "0.85 0.1 0.1 1", "0.95 0.95 0.95 1"
SKIN, BLACK = "0.87 0.67 0.52 1", "0.12 0.12 0.14 1"
HAIR = "0.15 0.10 0.07 1"
SLIDE_RANGE = 0.05             # rim points this close to a hem slide onto it
EPS = 1e-4
SLEEVE, HEM_ABOVE_KNEE = 0.13, 0.11
SHIRT_HEM_BELOW_HIP, SOCK_TOP_BELOW_KNEE, BOOT_TOP_ABOVE_ANKLE = 0.04, 0.05, 0.04


@dataclass
class Cut:
    """Keeps points with inside(points) >= 0; rim points may slide onto it."""
    inside: object
    slide: bool = True


@dataclass
class Piece:
    segments: tuple
    cuts: list = field(default_factory=list)


@dataclass
class Source:
    """The posed human: points, triangles, smooth normals, owners, weights."""
    posed: np.ndarray
    tris: np.ndarray
    normals: np.ndarray
    vseg: np.ndarray
    weights: np.ndarray          # (points, segments)
    names: list


@dataclass
class Layer:
    name: str
    rgba: str
    verts: np.ndarray
    tris: np.ndarray
    weights: np.ndarray


def plane(normal, level, slide=True):
    unit = np.asarray(normal, dtype=float)
    unit = unit / np.linalg.norm(unit)
    return Cut(lambda p: p @ unit - level, slide)


def vertex_normals(points, tris):
    """Smooth outward normals (area weighted)."""
    face = np.cross(points[tris[:, 1]] - points[tris[:, 0]],
                    points[tris[:, 2]] - points[tris[:, 0]])
    out = np.zeros_like(points)
    for corner in range(3):
        np.add.at(out, tris[:, corner], face)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


def segment_weights(bones, weights, count, names, segment_of_bone):
    """(count, segments) skin weights merged from bones to robot segments."""
    out = np.zeros((count, len(names)))
    for bone, (idx, w) in weights.items():
        out[idx, names.index(segment_of_bone(bones, bone))] += w
    return out


def boundary_edges(tris):
    """Edges used by exactly one triangle (the open rim of a piece of cloth)."""
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]],
                                    tris[:, [2, 0]]]), axis=1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    return uniq[count == 1]


def piece_mask(src, piece):
    keep = np.isin(src.vseg, piece.segments)
    for cut in piece.cuts:
        keep &= cut.inside(src.posed) >= 0
    return keep


def slide_onto(cut, points):
    """Newton steps along the cut's gradient until the points sit on it."""
    for _ in range(3):
        dist = cut.inside(points)
        grad = np.stack([(cut.inside(points + EPS * axis) - dist) / EPS
                         for axis in np.eye(3)], axis=1)
        points = points - (dist / (np.sum(grad ** 2, axis=1) + 1e-12))[:, None] * grad
    return points


def slide_border(points, border, pieces, masks):
    """Move rim points that sit just inside a hem exactly onto it (clean edge)."""
    done = np.zeros(len(points), dtype=bool)
    for piece, mask in zip(pieces, masks, strict=True):
        who = border & mask & ~done
        cuts = [c for c in piece.cuts if c.slide]
        if not who.any() or not cuts:
            continue
        dist = np.stack([c.inside(points[who]) for c in cuts])
        best, close = dist.argmin(axis=0), dist.min(axis=0) < SLIDE_RANGE
        moved = points[who]
        for i, cut in enumerate(cuts):
            use = close & (best == i)
            moved[use] = slide_onto(cut, moved[use])
        points[who] = moved
        done |= who


def smooth_rim(points, rim, rounds=5):
    """Even out the rim (Taubin: smooths without shrinking) to remove teeth."""
    ids = np.unique(rim)
    for _ in range(rounds):
        for gain in (0.5, -0.53):
            total, count = np.zeros_like(points), np.zeros(len(points))
            for a, b in ((0, 1), (1, 0)):
                np.add.at(total, rim[:, a], points[rim[:, b]])
                np.add.at(count, rim[:, a], 1.0)
            mean = total[ids] / count[ids, None]
            points[ids] += gain * (mean - points[ids])


def rim_ring(rim, copy_of):
    """Double-sided strip joining the shell edge to the skin (hem thickness)."""
    a, b = rim[:, 0], rim[:, 1]
    a2, b2 = copy_of[a], copy_of[b]
    forward = np.concatenate([np.stack([a, b, b2], 1), np.stack([a, b2, a2], 1)])
    return np.concatenate([forward, forward[:, ::-1]])


def cloth_layer(src, name, rgba, pieces, push):
    """Loose shell over the skin: kept points moved out by push(src, idx)."""
    masks = [piece_mask(src, p) for p in pieces]
    mask = np.any(masks, axis=0)
    tris = src.tris[mask[src.tris].all(axis=1)]
    used = np.unique(tris)
    border_ids = np.unique(boundary_edges(tris))
    border = np.zeros(len(src.posed), dtype=bool)
    border[border_ids] = True
    rest = src.posed.copy()
    slide_border(rest, border, pieces, masks)
    smooth_rim(rest, boundary_edges(tris))
    slide_border(rest, border, pieces, masks)              # flat hems stay flat
    local = -np.ones(len(src.posed), dtype=int)
    local[used] = np.arange(len(used))
    shell = rest[used] + push(src, used)
    copy_of = -np.ones(len(used), dtype=int)
    copy_of[local[border_ids]] = len(used) + np.arange(len(border_ids))
    rim = local[boundary_edges(tris)]
    return Layer(name, rgba,
                 np.concatenate([shell, rest[border_ids]]),
                 np.concatenate([local[tris], rim_ring(rim, copy_of)]),
                 np.concatenate([src.weights[used], src.weights[border_ids]]))


def skin_layer(src):
    used = np.unique(src.tris)
    local = -np.ones(len(src.posed), dtype=int)
    local[used] = np.arange(len(used))
    return Layer("skin", SKIN, src.posed[used], local[src.tris], src.weights[used])


# ---- the kit -----------------------------------------------------------------
def along(normal_scale, level=0.0):
    """Push function: move out along the normal by normal_scale(src, idx).

    level > 0 flattens the direction towards horizontal, so hems stay level."""
    def push(src, idx):
        direction = src.normals[idx] * np.array([1.0, 1.0, 1.0 - level])
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12
        return direction * normal_scale(src, idx)[:, None]
    return push


def ramp(value, start, end):
    """0 at start, 1 at end (clipped)."""
    return np.clip((value - start) / (end - start), 0.0, 1.0)


def arm_axis(ctx, side):
    origin, tip = ctx["arm_origin"][side], ctx["arm_tip"][side]
    return origin, (tip - origin) / np.linalg.norm(tip - origin)


def sleeve_progress(src, idx, ctx):
    """0 at the shoulder, 1 at the sleeve hem (0 for non-arm points)."""
    out = np.zeros(len(idx))
    for side in ("l", "r"):
        mine = src.vseg[idx] == f"upper_arm_{side}"
        origin, axis = arm_axis(ctx, side)
        out[mine] = ramp((src.posed[idx[mine]] - origin) @ axis, 0.0, SLEEVE)
    return out


def collar_cut(ctx):
    """Round neckline: skin inside a small oval around the neck, shirt outside."""
    cx, low = ctx["neck_x"], ctx["neck_z"] - 0.14

    def inside(p):
        x = p[:, 0] - cx
        reach = np.where(x > 0, 0.080, 0.056)          # lower at the front
        oval = (np.hypot(x / reach, p[:, 1] / 0.072) - 1.0) * 0.07   # ~ metres
        return np.where(p[:, 2] < low, 1.0, oval)      # only near the neck
    return Cut(inside)


def shirt_layer(src, ctx):
    hem = ctx["hip_z"] - SHIRT_HEM_BELOW_HIP
    pieces = [Piece(("torso", "pelvis", "thigh_l", "thigh_r"),
                    [collar_cut(ctx), plane((0, 0, 1), hem)])]
    for side in ("l", "r"):
        origin, axis = arm_axis(ctx, side)
        pieces.append(Piece((f"upper_arm_{side}",),
                            [plane(-axis, -(origin @ axis + SLEEVE))]))

    def thickness(s, idx):
        body = 0.024 + 0.026 * ramp(ctx["hip_z"] + 0.22 - s.posed[idx, 2], 0.0, 0.26)
        arm = 0.018 + 0.028 * sleeve_progress(s, idx, ctx)
        return np.where(np.char.startswith(s.vseg[idx].astype(str), "upper_arm"),
                        arm, body)
    return cloth_layer(src, "shirt", RED, pieces, along(thickness, 0.7))


def shorts_layer(src, ctx):
    top = ctx["hip_z"] + 0.08
    hem = ctx["knee_z"] + HEM_ABOVE_KNEE
    pieces = [Piece(("torso", "pelvis", "thigh_l", "thigh_r"),
                    [plane((0, 0, 1), hem), plane((0, 0, -1), -top, slide=False)])]

    def thickness(s, idx):
        flare = ramp(top - s.posed[idx, 2], 0.0, top - hem)
        side = np.where(np.char.endswith(s.vseg[idx].astype(str), "_l"), 1.0, -1.0)
        inward = np.clip(-side * s.normals[idx, 1], 0.0, 1.0)     # towards the other leg
        legs = np.char.startswith(s.vseg[idx].astype(str), "thigh")
        wide = (0.008 + 0.034 * flare ** 1.4) * np.where(legs, 1 - 0.6 * inward, 1.0)
        return np.where(legs, wide, 0.008 + 0.01 * flare)
    return cloth_layer(src, "shorts", WHITE, pieces, along(thickness, 0.85))


def socks_layer(src, ctx):
    bottom = ctx["ankle_z"] + BOOT_TOP_ABOVE_ANKLE
    top = ctx["knee_z"] - SOCK_TOP_BELOW_KNEE
    pieces = [Piece(("shank_l", "shank_r", "foot_l", "foot_r"),
                    [plane((0, 0, 1), bottom), plane((0, 0, -1), -top)])]
    return cloth_layer(src, "socks", WHITE, pieces,
                       along(lambda s, i: np.full(len(i), 0.004), 0.85))


def boots_layer(src, ctx):
    top = ctx["ankle_z"] + BOOT_TOP_ABOVE_ANKLE
    pieces = [Piece(("foot_l", "foot_r", "toe_l", "toe_r", "shank_l", "shank_r"),
                    [plane((0, 0, -1), -top)])]
    return cloth_layer(src, "boots", BLACK, pieces, along(lambda s, i: np.full(len(i), 0.007)))


def hair_layer(src, ctx):
    slope = np.array([-0.45, 0.0, 1.0])                  # hairline higher at the front
    level = (ctx["head_top"] - 0.075) * slope[2] + slope[0] * ctx["neck_x"]
    pieces = [Piece(("head",), [plane(slope, level / np.linalg.norm(slope))])]
    return cloth_layer(src, "hair", HAIR, pieces, along(lambda s, i: np.full(len(i), 0.008)))


def build_layers(src, ctx):
    """All display layers, lowest first."""
    return [skin_layer(src), shirt_layer(src, ctx), shorts_layer(src, ctx),
            socks_layer(src, ctx), boots_layer(src, ctx), hair_layer(src, ctx)]
