"""Watch the robot in a 3D window (macOS: run with .venv/bin/mjpython).

  .venv/bin/mjpython scripts/view.py                    # zero action (standing)
  .venv/bin/mjpython scripts/view.py --run runs/run     # a trained robot
  .venv/bin/mjpython scripts/view.py --walk --run runs/walk7 --speed 0.6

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
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.getup_track_env import GetUpTrackEnv
from humanoid_football.host_getup_env import HostGetUpEnv, HostTrackGetUpEnv
from humanoid_football.kick_env import KickEnv
from humanoid_football.loco_env import LocoEnv
from humanoid_football.view_live import run_is_saved
from humanoid_football.walk_env import WalkEnv


def load_policy(folder, env, steps):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    vec = VecNormalize.load(Path(folder) / "vecnorm.pkl", DummyVecEnv([lambda: env]))
    vec.training = False
    model = PPO.load(Path(folder) / "model", device="cpu")
    steps[0] = model.num_timesteps
    return lambda obs: model.predict(vec.normalize_obs(obs), deterministic=True)[0]


def draw_progress(viewer, env, trained, total):
    """A bar floating above the head: green part = share of training done."""
    share = float(np.clip(trained / total, 0.0, 1.0))
    top = env.data.xpos[env.pelvis] + np.array([0.0, 0.0, 1.45])
    scn = viewer.user_scn
    scn.ngeom = 2
    for i, (half, shift, rgba) in enumerate((
            (0.5, 0.0, (0.25, 0.25, 0.25, 0.8)),
            (max(0.5 * share, 1e-3), -0.5 + 0.5 * share, (0.1, 0.9, 0.2, 1.0)))):
        mujoco.mjv_initGeom(scn.geoms[i], mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([0.012, half, 0.012]),
                            top + np.array([0.0, shift, 0.0]),
                            np.eye(3).flatten(), np.array(rgba, dtype=np.float32))


def follow_robot(viewer, env):
    """Camera follows the robot from the front-side, a few metres away."""
    cam = viewer.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.pelvis
    cam.distance, cam.azimuth, cam.elevation = 4.5, 150, -12


def reset_options(args):
    """Start options for each kind of robot (get-up without help, loco clean)."""
    if args.kick:
        return {"start": 0}
    if args.getup:
        return {"assist": 0.0}
    if args.loco:
        return {"command": (args.speed, 0.0, 0.0), "randomize": False}
    return None


def order_speed(env, speed):
    """Give the walker one fixed order and return the matching observation."""
    env.command = (speed, 0.0)
    return env._observe(env.last_action)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=3)
    parser.add_argument("--run", help="folder with model.zip and vecnorm.pkl")
    parser.add_argument("--walk", action="store_true",
                        help="the speed-command walker (ignores --stage)")
    parser.add_argument("--kick", action="store_true",
                        help="the kick-copying robot (ignores --stage)")
    parser.add_argument("--getup", action="store_true",
                        help="the get-up robot: lying starts, no help force")
    parser.add_argument("--track", action="store_true",
                        help="with --getup: the robot that follows human get-up clips")
    parser.add_argument("--host", action="store_true",
                        help="with --getup: the HoST-recipe get-up robot")
    parser.add_argument("--loco", action="store_true",
                        help="the run/back/side-step robot; --speed = forward order")
    parser.add_argument("--total", type=float, default=40e6,
                        help="planned training steps (for the progress bar)")
    parser.add_argument("--speed", type=float, default=0.6,
                        help="ordered forward speed in m/s (with --walk)")
    args = parser.parse_args()
    env = (KickEnv() if args.kick else WalkEnv() if args.walk
           else ((HostTrackGetUpEnv() if args.track else HostGetUpEnv()) if args.host
              else GetUpTrackEnv() if args.track else GetUpEnv()) if args.getup else LocoEnv() if args.loco
           else FootballEnv(stage=args.stage))
    options = reset_options(args)
    obs, _ = env.reset(options=options)
    if args.walk:
        obs = order_speed(env, args.speed)
    steps = [0]
    while args.run and not run_is_saved(args.run):       # a new stage has no save yet: wait for it
        print("waiting for the first save of", args.run, flush=True)
        time.sleep(10)
    act = load_policy(args.run, env, steps) if args.run else (
        lambda _obs: np.zeros(env.nu))
    loaded_at = snapshot_time(args.run) if args.run else None
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        follow_robot(viewer, env)
        while viewer.is_running():
            start = time.time()
            obs, _, term, trunc, _ = env.step(act(obs))
            if args.walk:
                obs = order_speed(env, args.speed)
            if term or trunc:
                obs, _ = env.reset(options=reset_options(args))
                if args.walk:
                    obs = order_speed(env, args.speed)
                newest = snapshot_time(args.run) if args.run else None
                if newest != loaded_at:
                    act, loaded_at = load_policy(args.run, env, steps), newest
                    print(f"loaded newer robot ({steps[0] / 1e6:.1f}M steps)")
            if args.run:
                draw_progress(viewer, env, steps[0], args.total)
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - start)))


if __name__ == "__main__":
    main()
