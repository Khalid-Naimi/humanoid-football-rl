"""Human-shaped 3D meshes laid over the physics bodies (look only).

The physics keeps its simple capsules (hidden, group 3). These meshes are
visual only: no collision, no mass. Shapes are lofted tubes (a cross-section
ellipse changing along a line) and ellipsoids, so no files are downloaded.
Left side is built once; the right side is a mirror image.
"""
import struct
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

RED, WHITE = "0.85 0.1 0.1 1", "0.95 0.95 0.95 1"
SKIN, BLACK = "0.87 0.67 0.52 1", "0.12 0.12 0.14 1"
HAIR, EYES = "0.15 0.10 0.07 1", "0.08 0.05 0.04 1"

RING = 20
SIDED = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot", "toe")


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


# ---- body parts, each in the local frame of its physics body ---------------
def _torso():
    shirt = loft([(-0.03, 0.10, 0.16, 0, 0), (0.06, 0.095, 0.15, 0, 0),
                  (0.14, 0.09, 0.14, 0, 0), (0.26, 0.11, 0.175, 0.005, 0),
                  (0.36, 0.105, 0.19, 0, 0), (0.42, 0.075, 0.13, 0, 0),
                  (0.46, 0.045, 0.06, 0, 0)])
    return {"shirt": (shirt, RED)}


def _head():
    skin = [tube([(0, 0.045), (1, 0.04)], 0.09, direction=1),
            ellipsoid((0, 0, 0.16), (0.098, 0.080, 0.105)),
            ellipsoid((0.098, 0, 0.148), (0.022, 0.014, 0.028)),
            ellipsoid((0.05, 0, 0.085), (0.045, 0.045, 0.035))]
    skin += [ellipsoid((-0.005, s * 0.08, 0.16), (0.012, 0.006, 0.024))
             for s in (1, -1)]
    cap = loft([(0.20, 0.094, 0.077, -0.01, 0), (0.23, 0.080, 0.066, -0.01, 0),
                (0.26, 0.050, 0.040, -0.01, 0), (0.272, 0.020, 0.016, -0.01, 0)])
    hair = [cap, ellipsoid((-0.05, 0, 0.15), (0.055, 0.075, 0.075))]
    eyes = [ellipsoid((0.086, s * 0.032, 0.17), (0.011, 0.011, 0.011), 8)
            for s in (1, -1)]
    return {"skin": (merge(skin), SKIN), "hair": (merge(hair), HAIR),
            "eyes": (merge(eyes), EYES)}


def _upper_arm():
    skin = [tube([(0, 0.048), (0.25, 0.046), (0.55, 0.040), (1, 0.034)], 0.326),
            ellipsoid((0, 0, -0.326), (0.036, 0.036, 0.036))]
    sleeve = [tube([(0, 0.054), (1, 0.050)], 0.13),
              ellipsoid((0, 0, 0), (0.058, 0.058, 0.058))]
    return {"skin": (merge(skin), SKIN), "sleeve": (merge(sleeve), RED)}


def _forearm():
    arm = [tube([(0, 0.038), (0.15, 0.042), (0.6, 0.032), (1, 0.026)], 0.255),
           ellipsoid((0, 0, 0), (0.037, 0.037, 0.037))]
    return {"skin": (merge(arm), SKIN)}


def _hand():
    parts = [tube([(0, 0.018, 0.04), (0.5, 0.016, 0.045), (1, 0.012, 0.04)],
                  0.095)]
    for y, length in zip((-0.027, -0.009, 0.009, 0.027),
                         (0.085, 0.095, 0.09, 0.07), strict=True):
        parts.append(tube([(0, 0.0085), (1, 0.006)], length, z0=-0.09))
        parts[-1].verts += np.array([0.004, y, 0.0])
    thumb = tube([(0, 0.011), (1, 0.008)], 0.06, z0=-0.03)
    thumb.verts += np.array([0.024, -0.036, 0.0])
    return {"skin": (merge(parts + [thumb]), SKIN)}


def _thigh():
    skin = tube([(0, 0.082), (0.2, 0.079), (0.5, 0.066), (0.85, 0.056),
                 (1, 0.052)], 0.43)
    shorts = tube([(0, 0.088), (1, 0.083)], 0.215)
    return {"skin": (skin, SKIN), "shorts": (shorts, WHITE)}


def _shank():
    leg = [tube([(0, 0.054), (0.15, 0.057), (0.28, 0.060, 0.060, -0.01, 0),
                 (0.6, 0.042), (0.9, 0.032), (1, 0.034)], 0.43),
           ellipsoid((0, 0, 0), (0.056, 0.056, 0.056))]
    sock = tube([(0, 0.046), (0.6, 0.036), (1, 0.038)], 0.215, z0=-0.215)
    return {"skin": (merge(leg), SKIN), "sock": (sock, WHITE)}


def _foot():
    sole = along_x(loft([(-0.075, 0.032, 0.03, 0, -0.05),
                         (-0.05, 0.042, 0.035, 0, -0.045),
                         (0.02, 0.045, 0.035, 0, -0.045),
                         (0.08, 0.047, 0.03, 0, -0.05),
                         (0.13, 0.046, 0.026, 0, -0.054)]))
    collar = ellipsoid((-0.01, 0, -0.01), (0.06, 0.048, 0.05))
    return {"boot": (merge([sole, collar]), BLACK)}


def _toe():
    cap = along_x(loft([(0.0, 0.046, 0.03, 0, 0), (0.035, 0.046, 0.028, 0, -0.002),
                        (0.065, 0.036, 0.02, 0, -0.008),
                        (0.078, 0.02, 0.01, 0, -0.018)]))
    return {"boot": (cap, BLACK)}


def _pelvis():
    return {"shorts": (ellipsoid((0, 0, 0.02), (0.10, 0.17, 0.115)), WHITE)}


SEGMENTS = {"pelvis": _pelvis, "torso": _torso, "head": _head,
            "upper_arm": _upper_arm, "forearm": _forearm, "hand": _hand,
            "thigh": _thigh, "shank": _shank, "foot": _foot, "toe": _toe}


@lru_cache(maxsize=1)
def all_parts():
    """{mesh_name: (Mesh, rgba, segment, side_tag)} for the whole body."""
    out = {}
    for segment, build in SEGMENTS.items():
        for part, (mesh, rgba) in build().items():
            if segment in SIDED:
                out[f"{segment}_{part}_l"] = (mesh, rgba, segment, "l")
                out[f"{segment}_{part}_r"] = (mirror_y(mesh), rgba, segment, "r")
            else:
                out[f"{segment}_{part}"] = (mesh, rgba, segment, "")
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
