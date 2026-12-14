"""Mesh tools and the visual body (look only, no collision, no mass).

The physics uses simple hidden shapes (group 3). The visible body is the real
human mesh cut per bone (human_body.py). The loft/ellipsoid helpers here make
small pieces such as joint balls.
"""
import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

RED, WHITE = "0.85 0.1 0.1 1", "0.95 0.95 0.95 1"
SKIN, BLACK = "0.87 0.67 0.52 1", "0.12 0.12 0.14 1"
HAIR, EYES = "0.15 0.10 0.07 1", "0.08 0.05 0.04 1"

RING = 20


@dataclass
class Mesh:
    verts: np.ndarray
    faces: np.ndarray


def volume(mesh):
    """Signed volume; positive means faces point outward."""
    a, b, c = (mesh.verts[mesh.faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _oriented(verts, faces):
    mesh = Mesh(verts, faces)
    return mesh if volume(mesh) >= 0 else Mesh(verts, faces[:, ::-1].copy())


def loft(sections, ring=RING):
    """Tube along z. Each section is (z, rx, ry, cx, cy): an ellipse."""
    sections = sorted(sections, key=lambda s: s[0])
    ang = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    rings = [np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang),
                       np.full(ring, z)], axis=1)
             for z, rx, ry, cx, cy in sections]
    verts = np.concatenate(rings)
    j, k = np.arange(ring), (np.arange(ring) + 1) % ring
    faces = []
    for i in range(len(sections) - 1):
        a, b, c, d = (i * ring + j, i * ring + k,
                      (i + 1) * ring + j, (i + 1) * ring + k)
        faces += [np.stack([a, b, d], 1), np.stack([a, d, c], 1)]
    for index, flip in ((0, True), (len(sections) - 1, False)):
        z, _, _, cx, cy = sections[index]
        centre = len(verts)
        verts = np.concatenate([verts, [[cx, cy, z]]])
        first, second = index * ring + j, index * ring + k
        pair = (second, first) if flip else (first, second)
        faces.append(np.stack([np.full(ring, centre), *pair], 1))
    return _oriented(verts, np.concatenate(faces))


def ellipsoid(centre, radii, n=14):
    """Smooth ball with different radii on each axis."""
    phi = np.linspace(0.12, np.pi - 0.12, n)
    cx, cy, cz = centre
    return loft([(cz + radii[2] * np.cos(p), radii[0] * np.sin(p),
                  radii[1] * np.sin(p), cx, cy) for p in phi])


def _keys(rows):
    """Rows (t, r) or (t, rx, ry) or (t, rx, ry, cx, cy) -> full 5 columns."""
    full = []
    for row in rows:
        t, rx = row[0], row[1]
        ry = row[2] if len(row) > 2 else rx
        cx, cy = (row[3], row[4]) if len(row) > 4 else (0.0, 0.0)
        full.append((t, rx, ry, cx, cy))
    return np.array(full)


def _smooth(values, width=7):
    pad = width // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(width) / width
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid")
                     for i in range(values.shape[1])], axis=1)


def tube(rows, length, z0=0.0, direction=-1, samples=16):
    """Smooth limb along z from z0, going `direction` for `length` metres."""
    keys = _keys(rows)
    t = np.linspace(keys[0, 0], keys[-1, 0], 60)
    dense = np.stack([np.interp(t, keys[:, 0], keys[:, c])
                      for c in range(1, 5)], axis=1)
    dense = _smooth(dense)[np.linspace(0, 59, samples).astype(int)]
    ts = t[np.linspace(0, 59, samples).astype(int)]
    return loft([(z0 + direction * length * tt, *row)
                 for tt, row in zip(ts, dense, strict=True)])


def along_x(mesh):
    """Turn a z-lofted mesh so it runs along x (rotation, keeps winding)."""
    return Mesh(mesh.verts[:, [2, 0, 1]].copy(), mesh.faces)


def mirror_y(mesh):
    verts = mesh.verts * np.array([1.0, -1.0, 1.0])
    return Mesh(verts, mesh.faces[:, ::-1].copy())


def merge(meshes):
    offset, verts, faces = 0, [], []
    for mesh in meshes:
        verts.append(mesh.verts)
        faces.append(mesh.faces + offset)
        offset += len(mesh.verts)
    return Mesh(np.concatenate(verts), np.concatenate(faces))


def to_stl(mesh):
    """Binary STL bytes (what MuJoCo loads)."""
    tri = mesh.verts[mesh.faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    out = bytearray(80) + struct.pack("<I", len(tri))
    for n, t in zip(normal, tri, strict=True):
        out += struct.pack("<12fH", *n, *t.ravel(), 0)
    return bytes(out)


# ---- the whole body, from the real human mesh ------------------------------
@lru_cache(maxsize=1)
def all_parts():
    """{mesh_name: (Mesh, rgba, segment, side_tag)} for the whole body."""
    from humanoid_football.human_body import human_body
    from humanoid_football.human_segments import split_side
    out = {}
    for seg, parts in human_body().parts.items():
        base, side = split_side(seg)
        for label, (mesh, rgba) in parts.items():
            out[f"{seg}_{label}"] = (mesh, rgba, base, side)
    return out


def geoms_xml(segment, tag=""):
    """<geom> tags (visual only) for one physics body."""
    return "\n".join(
        f'<geom class="visual" mesh="{name}" rgba="{rgba}"/>'
        for name, (_, rgba, seg, side) in all_parts().items()
        if seg == segment and side == tag)


def asset_xml():
    return "\n".join(f'<mesh name="{n}" file="{n}.stl"/>' for n in all_parts())


def stl_assets():
    return {f"{n}.stl": to_stl(p[0]) for n, p in all_parts().items()}
