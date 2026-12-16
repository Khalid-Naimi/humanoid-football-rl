"""Build the human gait library for our robot from LAFAN1 walk, run and sprint clips.

  python scripts/make_gait_ref.py

Solves the joint angles of every clip once, cuts straight forward strides
(left lift-off to left lift-off), keeps at most 25 per 0.25 m/s of speed and
saves assets/gait_ref.npz (git-ignored: LAFAN1 may not be shared).
"""
from pathlib import Path

import numpy as np

from humanoid_football import bvh_mocap as bm
from humanoid_football import gait_lib as gl
from humanoid_football import kick_retarget as kr
from humanoid_football import motion_retarget as mr
from humanoid_football.scene import build_model

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ("walk*.bvh", "run*.bvh", "sprint*.bvh")
PER_BIN, BIN = 25, 0.25


def facing_of(joints):
    """Horizontal direction the pelvis faces, frames x 2."""
    out = []
    for i in range(len(joints["root"])):
        _, rot = kr.pelvis_frame({k: v[i] for k, v in joints.items()})
        out.append(rot[:2, 0] / max(np.linalg.norm(rot[:2, 0]), 1e-9))
    return np.array(out)


def cycles_of(rig, path):
    clip = bm.read_bvh(path)
    joints = bm.cmu_style_joints(bm.joint_positions(clip))
    cycles = gl.find_cycles(joints["lfoot"][:, 2], joints["root"], clip.rate, facing_of(joints))
    if not cycles:
        return []
    q, _, _ = mr.solve_frames(rig, joints)
    q = kr.smooth(q, 3)
    return [{**c, "q": gl.resample_cycle(q[c["start"]:c["end"] + 1])} for c in cycles]


def thin(cycles):
    """At most PER_BIN cycles per speed bin, spread over the clips."""
    rng, kept, bins = np.random.default_rng(0), [], {}
    for i in rng.permutation(len(cycles)):
        b = int(cycles[i]["speed"] / BIN)
        if bins.get(b, 0) < PER_BIN:
            bins[b] = bins.get(b, 0) + 1
            kept.append(cycles[i])
    return kept


def main():
    rig = kr.Rig(build_model())
    cycles = []
    for pattern in PATTERNS:
        for path in sorted((ROOT / "assets" / "lafan1" / "bvh").glob(pattern)):
            found = cycles_of(rig, path)
            print(path.name, len(found), "cycles")
            cycles += found
    kept = thin(gl.drop_odd_periods(cycles))
    gl.save(ROOT / "assets" / "gait_ref.npz", [c["speed"] for c in kept],
            [c["period"] for c in kept], [c["q"] for c in kept])
    speeds = np.array([c["speed"] for c in kept])
    print("kept", len(kept), "of", len(cycles), "speed range", speeds.min().round(2), speeds.max().round(2))


if __name__ == "__main__":
    main()
