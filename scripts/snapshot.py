"""Save a picture of the scene to a PNG. Usage: python scripts/snapshot.py out.png"""
import sys

import mujoco
import numpy as np
from PIL import Image

from humanoid_football.env import FootballEnv

out = sys.argv[1] if len(sys.argv) > 1 else "snapshot.png"
env = FootballEnv()
env.reset(seed=1)
env.data.qpos[:2] = [-3, 0]
env.put_ball((0.5, 0.5, 0.11))
renderer = mujoco.Renderer(env.model, 540, 960)
cam = mujoco.MjvCamera()
cam.lookat[:] = [-1.5, 0.5, 0.9]
cam.distance, cam.azimuth, cam.elevation = 9.0, 125, -18
renderer.update_scene(env.data, cam)
Image.fromarray(renderer.render()).save(out)
print("saved", out)
