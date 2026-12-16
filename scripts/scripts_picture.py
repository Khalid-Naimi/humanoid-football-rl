"""Filmstrip of a retargeted motion (robot posed frame by frame, no physics)."""
import mujoco
import numpy as np
from PIL import Image


def filmstrip(model, ref, path, count=8):
    data, renderer = mujoco.MjData(model), mujoco.Renderer(model, 360, 480)
    cam, frames = mujoco.MjvCamera(), []
    cam.distance, cam.elevation, cam.azimuth = 3.2, -5, 90
    adr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    for i in np.linspace(0, len(ref["q"]) - 1, count).astype(int):
        data.qpos[:3], data.qpos[3:7] = ref["pelvis_pos"][i], ref["pelvis_quat"][i]
        data.qpos[adr] = ref["q"][i]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [ref["pelvis_pos"][i][0], ref["pelvis_pos"][i][1], 0.6]
        renderer.update_scene(data, cam)
        frames.append(renderer.render())
    half = count // 2
    Image.fromarray(np.vstack([np.hstack(frames[:half]), np.hstack(frames[half:])])).save(path)
