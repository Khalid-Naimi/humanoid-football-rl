"""Pass/fail check for the locomotion stage (exit 0 pass, 1 fail, 2 could not run).

  python scripts/gate_loco.py --run runs/loco1

Clean robot (no random physics), 10 episodes of 12 s per order with the saved
policy. Orders: stand, walk 0.5 / 1.0 / 1.5, run 2.0, back-pedal, side-step,
turn on the spot, walk while turning, and two push tests (a 250 N shove for
0.1 s while standing and while walking at 1.0 m/s). Pass = no falls and speed
within the tolerance (turn rate within 0.25 rad/s); push tests: at most 10% falls.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.gate_util import exit_2_on_error
from humanoid_football.loco_env import LocoEnv

EPISODES, STEPS, MAX_TURN_ERROR = 10, 600, 0.25


def _order(name, command, speed_tol=0.2, push=None, max_fall=0.0):
    return {"name": name, "command": command, "push": push,
            "speed_tol": speed_tol, "max_fall": max_fall}


ORDERS = [
    _order("stand still", (0.0, 0.0, 0.0), 0.15),
    _order("walk 0.5 m/s", (0.5, 0.0, 0.0)),
    _order("walk 1.0 m/s", (1.0, 0.0, 0.0)),
    _order("walk 1.5 m/s", (1.5, 0.0, 0.0), 0.3),
    _order("run 2.0 m/s", (2.0, 0.0, 0.0), 0.4),
    _order("back-pedal 0.5 m/s", (-0.5, 0.0, 0.0), 0.25),
    _order("side-step 0.4 m/s", (0.0, 0.4, 0.0), 0.25),
    _order("turn on the spot 0.8 rad/s", (0.0, 0.0, 0.8), 0.2),
    _order("walk 0.5 m/s turning 0.4", (0.5, 0.0, 0.4)),
    _order("push 250 N while standing", (0.0, 0.0, 0.0), None, 250.0, 0.10),
    _order("push 250 N while walking 1.0", (1.0, 0.0, 0.0), None, 250.0, 0.10),
]


def run_episode(venv, model, env, order):
    """One 12 s try under a fixed order; None if he fell, else the speed rows."""
    venv.reset()
    env.reset(options={"command": order["command"], "randomize": False,
                       "push": order["push"]})
    data = {"fwd": [], "side": [], "yaw": []}
    for _ in range(STEPS):
        env.command = tuple(order["command"])
        obs = venv.normalize_obs(env._observe(env.last_action)[None])
        action, _ = model.predict(obs, deterministic=True)
        _, _, done, info = venv.step(action)
        if info[0]["fell"]:
            return None
        if done[0]:
            break
        data["fwd"].append(info[0]["forward_speed"])
        data["side"].append(info[0]["side_speed"])
        data["yaw"].append(info[0]["yaw_rate"])
    return data


def judge(order, rows_list):
    """Fall rate and speed errors for one order -> (text, ok)."""
    done = [r for r in rows_list if r is not None]
    fall = 1 - len(done) / len(rows_list)
    if not done:
        return f"fall rate {fall:.0%} -> FAIL", False
    ok, text = fall <= order["max_fall"], f"fall rate {fall:.0%}"
    if order["speed_tol"] is not None:
        skip = lambda v: np.array(v[len(v) // 4:])          # ignore the start-up
        cmd = order["command"]
        errors = [np.mean([abs(skip(r[key]).mean() - target) for r in done])
                  for key, target in (("fwd", cmd[0]), ("side", cmd[1]))]
        turn = np.mean([abs(skip(r["yaw"]).mean() - cmd[2]) for r in done])
        ok &= max(errors) <= order["speed_tol"] and turn <= MAX_TURN_ERROR
        text += (f", speed error {errors[0]:.2f} / {errors[1]:.2f} m/s, "
                 f"turn error {turn:.2f} rad/s")
    return text + (" -> PASS" if ok else " -> FAIL"), bool(ok)


def write_gate(folder, results):
    """gate.json: what the chain reads. score = share of passed orders."""
    passed = sum(r["pass"] for r in results)
    data = {"pass": passed == len(results), "score": passed / len(results),
            "orders": results}
    (Path(folder) / "gate.json").write_text(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    folder = Path(parser.parse_args().run)
    venv = VecNormalize.load(folder / "vecnorm.pkl",
                             DummyVecEnv([lambda: LocoEnv(randomize=False)]))
    venv.training, venv.norm_reward = False, False
    model, env = PPO.load(folder / "model", device="cpu"), venv.venv.envs[0]
    results = []
    for order in ORDERS:
        rows = [run_episode(venv, model, env, order) for _ in range(EPISODES)]
        text, good = judge(order, rows)
        results.append({"order": order["name"], "text": text, "pass": good})
        print(f"{order['name']}: {text}")
    ok = all(r["pass"] for r in results)
    print("LOCOMOTION", "PASS" if ok else "FAIL")
    write_gate(folder, results)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    exit_2_on_error(main)
