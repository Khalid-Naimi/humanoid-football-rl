"""Build get-up reference motions for our robot from LAFAN1 (Ubisoft, CC BY-NC-ND 4.0).

  python scripts/make_getup_ref.py [--picture runs/getup_ref.png]

Finds every lie-down-then-stand-up in the six fallAndGetUp clips, retargets each
(and its left-right mirror), keeps those that pass the checks and are at most
7.5 s long, saves assets/getup_ref.npz (git-ignored: LAFAN1 may not be shared).
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from humanoid_football import bvh_mocap as bm
from humanoid_football import kick_retarget as kr
from humanoid_football import motion_retarget as mr
from humanoid_football.scene import build_model
from scripts_picture import filmstrip

ROOT = Path(__file__).resolve().parent.parent
MAX_SECONDS = 7.5


def segments_of(path):
    clip = bm.read_bvh(path)
    joints = bm.cmu_style_joints(bm.joint_positions(clip))
    for start, end in mr.getup_segments(joints["head"][:, 2], clip.rate):
        yield clip.rate, {k: v[start:end] for k, v in joints.items()}


def build(rig):
    motions, skipped = [], Counter()
    for path in sorted((ROOT / "assets" / "lafan1" / "bvh").glob("fallAndGetUp*.bvh")):
        for rate, joints in segments_of(path):
            ref = mr.retarget_motion(rig, joints, rate)
            report = mr.check_motion(rig, ref)
            if not report["ok"] or len(ref["q"]) * ref["dt"] > MAX_SECONDS:
                skipped[path.name] += 1
                continue
            motions += [ref, mr.mirror_motion(rig, ref)]
    return motions, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--picture", default=str(ROOT / "runs" / "getup_ref.png"))
    args = parser.parse_args()
    model = build_model()
    motions, skipped = build(kr.Rig(model))
    print("kept", len(motions), Counter(m["kind"] for m in motions), "skipped", dict(skipped))
    mr.save_motions(motions, ROOT / "assets" / "getup_ref.npz")
    filmstrip(model, motions[0], args.picture)
    print("picture:", args.picture)


if __name__ == "__main__":
    main()
