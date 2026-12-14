"""Close-up pictures with every joint drawn. Usage: python scripts/snapshot_joints.py out_prefix"""
import sys

import mujoco
from PIL import Image

from humanoid_football.env import FootballEnv

prefix = sys.argv[1] if len(sys.argv) > 1 else "joints"
env = FootballEnv()
env.reset(seed=1)
env.data.qpos[:2] = [0, 0]
env.put_ball((5, 5, 0.11))
model = env.model
robot_geoms = model.geom_contype == 2
model.geom_rgba[robot_geoms, 3] = 0.35          # see-through body
model.vis.scale.jointlength, model.vis.scale.jointwidth = 0.9, 0.12
option = mujoco.MjvOption()
option.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
renderer = mujoco.Renderer(model, 700, 700)
for name, azimuth in (("side", 90), ("back", 180)):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.9]
    cam.distance, cam.azimuth, cam.elevation = 3.2, azimuth, -5
    renderer.update_scene(env.data, cam, option)
    Image.fromarray(renderer.render()).save(f"{prefix}_{name}.png")
    print("saved", f"{prefix}_{name}.png")
