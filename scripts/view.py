"""Watch the robot in a 3D window (macOS: run with .venv/bin/mjpython).

  .venv/bin/mjpython scripts/view.py                    # zero action (standing)
  .venv/bin/mjpython scripts/view.py --run runs/run     # a trained robot

With --run, the newest saved robot is reloaded after every try, so you can
watch it improve while train.py is still running.
"""
import argparse
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

from humanoid_football.checkpoint import snapshot_time
from humanoid_football.env import FootballEnv


def load_policy(folder, env):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    vec = VecNormalize.load(Path(folder) / "vecnorm.pkl", DummyVecEnv([lambda: env]))
    vec.training = False
    model = PPO.load(Path(folder) / "model", device="cpu")
    return lambda obs: model.predict(vec.normalize_obs(obs), deterministic=True)[0]


def follow_robot(viewer, env):
    """Camera follows the robot from the front-side, a few metres away."""
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.pelvis
    cam.distance, cam.azimuth, cam.elevation = 4.5, 150, -12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=3)
    parser.add_argument("--run", help="folder with model.zip and vecnorm.pkl")
    args = parser.parse_args()
    env = FootballEnv(stage=args.stage)
    obs, _ = env.reset()
    act = load_policy(args.run, env) if args.run else (
        lambda _obs: np.zeros(env.nu))
    loaded_at = snapshot_time(args.run) if args.run else None
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        follow_robot(viewer, env)
        while viewer.is_running():
            start = time.time()
            obs, _, term, trunc, _ = env.step(act(obs))
            if term or trunc:
                obs, _ = env.reset()
                newest = snapshot_time(args.run) if args.run else None
                if newest != loaded_at:
                    act, loaded_at = load_policy(args.run, env), newest
                    print("loaded newer robot")
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - start)))


if __name__ == "__main__":
    main()
