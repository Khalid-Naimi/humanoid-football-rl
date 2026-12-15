"""Pass/fail check for the speed-command walker.

Example: python scripts/eval_walk.py --run runs/walk10
Each order is held for 50 episodes of 20 s with the saved policy.
Orders: walk 0.5 m/s, walk 1.0 m/s, stand still, walk 0.5 m/s while turning.
Pass = no falls, speed within 0.2 m/s and turn rate within 0.2 rad/s of the
order; when walking also: feet lift at least 5 cm, both feet off the ground
less than 10% of the time, at most 2.5 steps/s per foot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from humanoid_football.gate_util import exit_2_on_error
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.walk_env import WalkEnv

ORDERS = ((0.5, 0.0), (1.0, 0.0), (0.0, 0.0), (0.5, 0.4))   # (m/s, rad/s)
EPISODES, STEPS = 50, 1000
MAX_SPEED_ERROR, MAX_TURN_ERROR, MIN_LIFT = 0.2, 0.2, 0.05
MAX_FLIGHT, MAX_CADENCE = 0.10, 2.5   # both feet up; touchdowns/s per foot


def gait_stats(down):
    """(share of time both feet are up, touchdowns per second per foot)."""
    flight = float(np.mean(~down.any(axis=1)))
    landings = np.sum(down[1:] & ~down[:-1], axis=0).mean()
    return flight, float(landings / (len(down) * 0.02))


def run_episode(venv, model, env, order):
    """One 20 s try under a fixed order; returns None if he fell."""
    venv.reset()
    rows = {"fwd": [], "yaw": [], "lift": [], "down": []}
    for _ in range(STEPS):
        env.command = order
        obs = env._observe(env.last_action)[None]
        action, _ = model.predict(venv.normalize_obs(obs), deterministic=True)
        _, _, done, info = venv.step(action)
        if info[0]["fell"]:
            return None
        if done[0]:                      # the 20 s time limit is not a fall
            break
        rows["fwd"].append(info[0]["forward_speed"])
        rows["yaw"].append(info[0]["yaw_rate"])
        rows["lift"].append(max(info[0]["foot_height"]))
        rows["down"].append(env._feet_on_ground())
    return rows


def judge(order, rows_list):
    """Fall rate and the averaged measurements for one order -> (text, ok)."""
    done = [r for r in rows_list if r is not None]
    fall = 1 - len(done) / len(rows_list)
    if not done:
        return f"fall rate {fall:.0%} -> FAIL", False
    skip = lambda v: np.array(v[len(v) // 4:])      # ignore the start-up
    speed_err = np.mean([abs(skip(r["fwd"]).mean() - order[0]) for r in done])
    turn_err = np.mean([abs(skip(r["yaw"]).mean() - order[1]) for r in done])
    ok = (fall == 0 and speed_err <= MAX_SPEED_ERROR
          and turn_err <= MAX_TURN_ERROR)
    text = (f"fall rate {fall:.0%}, speed error {speed_err:.2f} m/s, "
            f"turn error {turn_err:.2f} rad/s")
    if order != (0.0, 0.0):
        lift = np.mean([np.percentile(r["lift"], 95) for r in done])
        fly, rate = np.mean([gait_stats(np.array(r["down"])) for r in done], axis=0)
        ok &= lift >= MIN_LIFT and fly <= MAX_FLIGHT and rate <= MAX_CADENCE
        text += (f", foot lift {lift * 100:.1f} cm, both feet up {fly:.0%}, "
                 f"{rate:.1f} steps/s per foot")
    return text + (" -> PASS" if ok else " -> FAIL"), bool(ok)


def write_gate(folder, results):
    """gate.json: what the chain and the viewer read. score = passed orders."""
    passed = sum(r["pass"] for r in results)
    data = {"pass": passed == len(results), "score": passed / len(results),
            "orders": results}
    (Path(folder) / "gate.json").write_text(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    folder = Path(args.run)
    venv = VecNormalize.load(folder / "vecnorm.pkl", DummyVecEnv([WalkEnv]))
    venv.training, venv.norm_reward = False, False
    model = PPO.load(folder / "model", device="cpu")
    env = venv.venv.envs[0]
    results = []
    for order in ORDERS:
        rows = [run_episode(venv, model, env, order) for _ in range(EPISODES)]
        text, good = judge(order, rows)
        results.append({"order": list(order), "text": text, "pass": good})
        print(f"order {order[0]} m/s, turn {order[1]} rad/s: {text}")
    ok = all(r["pass"] for r in results)
    print("WALKING", "PASS" if ok else "FAIL")
    write_gate(folder, results)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    exit_2_on_error(main)
