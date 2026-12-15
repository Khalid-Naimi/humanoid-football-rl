"""Pass/fail check for the speed-command walker.

Example: python scripts/eval_walk.py --run runs/walk0
For each ordered speed, 50 episodes of 20 s are run with the saved policy.
Pass = no falls, speed within 0.2 m/s of the order, feet lift at least 5 cm,
both feet off the ground less than 10% of the time, at most 2.5 steps/s per foot.
"""
import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.walk_env import WalkEnv

SPEEDS = (0.5, 1.0)
EPISODES, STEPS = 50, 1000
MAX_SPEED_ERROR, MIN_LIFT, MAX_FALL_RATE = 0.2, 0.05, 0.0
MAX_FLIGHT, MAX_CADENCE = 0.10, 2.5   # both feet up; touchdowns/s per foot


def gait_stats(down):
    """(share of time both feet are up, touchdowns per second per foot)."""
    flight = float(np.mean(~down.any(axis=1)))
    landings = np.sum(down[1:] & ~down[:-1], axis=0).mean()
    return flight, float(landings / (len(down) * 0.02))


def run_speed(venv, model, env, speed):
    """Hold one ordered speed for every episode; return the measurements."""
    falls, errors, lifts, flight, cadence = 0, [], [], [], []
    for _ in range(EPISODES):
        obs = venv.reset()
        env.command = (speed, 0.0)
        obs = env._observe(env.last_action)[None]
        fwd, height, down = [], [], []
        for _ in range(STEPS):
            action, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
            _, _, done, info = venv.step(action)
            env.command = (speed, 0.0)               # keep the same order
            obs = env._observe(env.last_action)[None]
            if done[0]:
                falls += int(info[0]["fell"])
                break
            fwd.append(info[0]["forward_speed"])
            height.append(max(info[0]["foot_height"]))
            down.append(env._feet_on_ground())
        if fwd:
            errors.append(abs(np.mean(fwd[len(fwd) // 4:]) - speed))
            lifts.append(np.percentile(height, 95))
            flight.append(gait_stats(np.array(down)))
    stats = np.mean(flight, axis=0)
    return (falls / EPISODES, float(np.mean(errors)), float(np.mean(lifts)),
            float(stats[0]), float(stats[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    folder = Path(args.run)
    venv = DummyVecEnv([WalkEnv])
    venv = VecNormalize.load(folder / "vecnorm.pkl", venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(folder / "model", device="cpu")
    env = venv.venv.envs[0]
    ok = True
    for speed in SPEEDS:
        fall, error, lift, fly, rate = run_speed(venv, model, env, speed)
        good = (fall <= MAX_FALL_RATE and error <= MAX_SPEED_ERROR
                and lift >= MIN_LIFT and fly <= MAX_FLIGHT
                and rate <= MAX_CADENCE)
        ok &= good
        print(f"order {speed} m/s: fall rate {fall:.0%}, speed error "
              f"{error:.2f} m/s, foot lift {lift * 100:.1f} cm, both feet up "
              f"{fly:.0%}, {rate:.1f} steps/s per foot -> "
              f"{'PASS' if good else 'FAIL'}")
    print("WALKING", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
