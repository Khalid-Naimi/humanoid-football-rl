"""Build the reference kick for our robot from CMU mocap subject 10.

  python scripts/make_kick_ref.py [--picture runs/kick_ref.png]

Tries every kick clip, keeps the best one that passes the checks (fastest
kicking foot), saves assets/kick_ref_r.npz (right foot) and kick_ref_l.npz.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from humanoid_football import cmu_mocap as cm
from humanoid_football import kick_retarget as kr
from humanoid_football.scene import build_model

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ("10_01", "10_02", "10_03", "10_05", "10_06")


def best_clip(rig, skeleton):
    """(name, clip, report) of the passing kick with the fastest foot."""
    found = []
    for name in CLIPS:
        frames = cm.read_amc(ROOT / "assets" / "cmu10" / f"{name}.amc")
        ref = kr.retarget_clip(rig, skeleton, frames)
        report = kr.check_clip(rig, ref)
        print(name, ref["kick_side"], {k: round(float(v), 2) for k, v in report.items()})
        if report["ok"] and ref["settled"]:       # must end standing, not mid-stride
            found.append((report["kick_foot_peak_speed"], name, ref, report))
    if not found:
        raise SystemExit("no clip passed the checks")
    speed, name, ref, report = max(found, key=lambda f: f[0])
    return name, ref, report


def picture(model, ref, path, count=8):
    """Filmstrip of the kick (robot posed frame by frame, no physics)."""
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, 360, 480)
    cam, frames = mujoco.MjvCamera(), []
    cam.distance, cam.elevation, cam.azimuth = 3.2, -5, 90
    adr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    for i in np.linspace(0, len(ref["q"]) - 1, count).astype(int):
        data.qpos[:3], data.qpos[3:7] = ref["pelvis_pos"][i], ref["pelvis_quat"][i]
        data.qpos[adr] = ref["q"][i]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [ref["pelvis_pos"][i][0], 0.0, 0.8]
        renderer.update_scene(data, cam)
        frames.append(renderer.render())
    half = count // 2
    Image.fromarray(np.vstack([np.hstack(frames[:half]), np.hstack(frames[half:])])).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--picture", default=str(ROOT / "runs" / "kick_ref.png"))
    args = parser.parse_args()
    model = build_model()
    rig, skeleton = kr.Rig(model), cm.read_asf(ROOT / "assets" / "cmu10" / "10.asf")
    name, ref, report = best_clip(rig, skeleton)
    print("chosen", name, report)
    (ROOT / "assets").mkdir(exist_ok=True)
    kr.save_clip(ref, ROOT / "assets" / f"kick_ref_{ref['kick_side']}.npz")
    mirrored = kr.mirror_clip(rig, ref)
    kr.save_clip(mirrored, ROOT / "assets" / f"kick_ref_{mirrored['kick_side']}.npz")
    picture(model, ref, args.picture)
    print("picture:", args.picture)


if __name__ == "__main__":
    main()
