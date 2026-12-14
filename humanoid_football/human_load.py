"""Read the MakeHuman files (CC0): body mesh, skeleton, skin weights.

Get the files with `python scripts/fetch_human_mesh.py`. They are plain data
and are never executed. MakeHuman axes: y up, x = character's left, z = front,
units about 10 cm. We convert to robot axes: x front, y left, z up, metres,
height 1.75 m, soles on z = 0, hips at x = 0.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "makehuman"
FILES = ("base.obj", "default.mhskel", "default_weights.mhw")
RACES = ("african", "asian", "caucasian")      # blended equally, like MakeHuman
GENDER = "male"
BODY_HEIGHT = 1.75


@dataclass
class Bone:
    head: np.ndarray
    tail: np.ndarray
    parent: str | None


def target_files(gender=GENDER):
    return [f"targets/{race}-{gender}-young.target" for race in RACES]


def assets_available(folder=ASSET_DIR):
    needed = list(FILES) + target_files()
    return all((Path(folder) / name).exists() for name in needed)


def read_target(path, count):
    """Per-vertex offsets (dx, dy, dz) from a MakeHuman .target file."""
    offsets = np.zeros((count, 3))
    with open(path) as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"):
                parts = line.split()
                offsets[int(parts[0])] = [float(x) for x in parts[1:4]]
    return offsets


def apply_gender(verts, folder, gender=GENDER):
    """Base mesh + average of the three race targets for the gender."""
    shift = sum(read_target(Path(folder) / name, len(verts))
                for name in target_files(gender))
    return verts + shift / len(RACES)


def read_obj(path):
    """(vertices, body quads). Only the 'body' group, not helper shapes."""
    verts, quads, group = [], [], None
    with open(path) as handle:
        for line in handle:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("g "):
                group = line.split()[1]
            elif line.startswith("f ") and group == "body":
                quads.append([int(p.split("/")[0]) - 1
                              for p in line.split()[1:]])
    return np.array(verts), np.array(quads)


def read_skeleton(path, verts):
    """{bone name: Bone}. Joint positions are the mean of helper vertices."""
    data = json.loads(Path(path).read_text())
    where = {name: verts[idx].mean(axis=0) for name, idx in data["joints"].items()}
    return {name: Bone(where[b["head"]], where[b["tail"]], b["parent"])
            for name, b in data["bones"].items()}


def read_weights(path):
    """{bone name: (vertex indices, weights)}."""
    raw = json.loads(Path(path).read_text())["weights"]
    return {bone: (np.array([int(i) for i, _ in pairs]),
                   np.array([float(w) for _, w in pairs]))
            for bone, pairs in raw.items()}


@dataclass
class Frame:
    """MakeHuman coordinates -> robot coordinates (metres)."""
    scale: float
    y_floor: float
    x_hip: float

    def points(self, p):
        p = np.asarray(p, dtype=float)
        out = np.stack([(p[..., 2] - self.x_hip) * self.scale,
                        p[..., 0] * self.scale,
                        (p[..., 1] - self.y_floor) * self.scale], axis=-1)
        return out


def make_frame(verts, quads, bones):
    used = verts[np.unique(quads)]
    y_floor, y_top = used[:, 1].min(), used[:, 1].max()
    x_hip = (bones["upperleg01.L"].head[2] + bones["upperleg01.R"].head[2]) / 2
    return Frame(BODY_HEIGHT / (y_top - y_floor), y_floor, x_hip)


def load_human(folder=ASSET_DIR):
    """Everything in robot coordinates: verts, quads, bones, weights."""
    folder = Path(folder)
    verts, quads = read_obj(folder / "base.obj")
    verts = apply_gender(verts, folder)          # also moves skeleton helpers
    bones = read_skeleton(folder / "default.mhskel", verts)
    frame = make_frame(verts, quads, bones)
    robot_bones = {n: Bone(frame.points(b.head), frame.points(b.tail), b.parent)
                   for n, b in bones.items()}
    weights = read_weights(folder / "default_weights.mhw")
    return frame.points(verts), quads, robot_bones, weights
