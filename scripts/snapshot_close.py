"""Close-up of the robot from the front. Usage: python scripts/snapshot_close.py out.png"""
import sys

import mujoco
from PIL import Image

from humanoid_football.env import FootballEnv

env = FootballEnv()
env.reset(seed=1)
env.data.qpos[:2] = [0, 0]
env.data.qpos[3:7] = [1, 0, 0, 0]  # face the goal (+x)
env.put_ball((5, 5, 0.11))
renderer = mujoco.Renderer(env.model, 700, 700)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.9]
cam.distance, cam.azimuth, cam.elevation = 3.0, float(sys.argv[2]) if len(sys.argv) > 2 else 180, -5
renderer.update_scene(env.data, cam)
Image.fromarray(renderer.render()).save(sys.argv[1] if len(sys.argv) > 1 else "close.png")
