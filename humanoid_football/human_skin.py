"""Smooth skinned body for display: generic skin and loose-cloth machinery.

Every layer shares the MakeHuman skin weights, so the whole body bends
smoothly at the joints (MuJoCo <skin>) instead of rigid parts with gaps.
Clothes are loose shells pushed out from the skin, so shorts can be baggy.
Display only: nothing here touches the physics.
"""
from dataclasses import dataclass, field

import numpy as np

SLIDE_RANGE = 0.05             # rim points this close to a hem slide onto it
EPS = 1e-4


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


def subdivide(src):
    """Split every triangle in four (same surface, twice the rows): thin trim
    bands and hems then follow the cloth edge more closely."""
    tri = src.tris
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]],
                                    tri[:, [2, 0]]]), axis=1)
    uniq, inverse = np.unique(edges, axis=0, return_inverse=True)
    count = len(src.posed)
    mid = count + inverse.reshape(3, -1)                 # edge 01, 12, 20 per triangle
    a, b, c = tri.T
    tris = np.concatenate([np.stack([a, mid[0], mid[2]], 1),
                           np.stack([b, mid[1], mid[0]], 1),
                           np.stack([c, mid[2], mid[1]], 1),
                           np.stack([mid[0], mid[1], mid[2]], 1)])
    posed = np.concatenate([src.posed, src.posed[uniq].mean(axis=1)])
    weights = np.concatenate([src.weights, src.weights[uniq].mean(axis=1)])
    vseg = np.array(src.names)[weights.argmax(axis=1)]
    return Source(posed, tris, vertex_normals(posed, tris), vseg, weights, src.names)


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


def smooth_rim(points, rim, rounds=10):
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
    if not len(tris):
        raise ValueError(f"layer {name} has no triangles: make its region wider")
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


def skin_layer(src, rgba):
    used = np.unique(src.tris)
    local = -np.ones(len(src.posed), dtype=int)
    local[used] = np.arange(len(used))
    return Layer("skin", rgba, src.posed[used], local[src.tris], src.weights[used])


# ---- helpers shared by the kit -------------------------------------------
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
