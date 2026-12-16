"""Pass/fail check for the get-up policy (exit 0 pass, 1 fail, 2 could not run).

  python scripts/gate_getup.py --run runs/getup1

100 tries (25 each: lying on the back, on the front, on the side, tumbled), no
help force. A try succeeds when the robot is standing (pelvis >= 0.82 m, head
>= 1.35 m, torso within 26 degrees of vertical) for 2 s in a row and is done
within 250 steps (5 s: up within 3 s, then held 2 s): a game does not wait.
Pass needs 90% of all tries, and at least 80% on the back and on the front
separately.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.gate_util import exit_2_on_error
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.getup_track_env import GetUpTrackEnv

TRIES_PER_MODE = 25
GATE_MODES = ("back", "front", "side", "random")
MIN_SUCCESS, MIN_BACK_FRONT = 0.90, 0.80
MAX_GET_UP_STEPS = 250          # standing within 3 s, then held 2 s (a game does not wait)


def run_try(venv, model, env, mode):
    """One get-up attempt from a lying start of the given kind."""
    venv.reset()
    env.reset(options={"mode": mode, "assist": 0.0})
    obs = venv.normalize_obs(env._observe(env.last_action)[None])
    steps, success = 0, False
    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)
        steps += 1
        if done[0]:
            success = bool(info[0]["success"])
            break
    return {"mode": mode, "success": success, "steps": steps}


def judge(results):
    """(passed, metrics) from a list of try results."""
    won_try = lambda r: bool(r["success"] and r["steps"] <= MAX_GET_UP_STEPS)
    by_mode = {m: float(np.mean([won_try(r) for r in results if r["mode"] == m]))
               for m in GATE_MODES if any(r["mode"] == m for r in results)}
    won = [r["steps"] for r in results if won_try(r)]
    success = float(np.mean([won_try(r) for r in results]))
    ok = (success >= MIN_SUCCESS
          and by_mode.get("back", 0.0) >= MIN_BACK_FRONT
          and by_mode.get("front", 0.0) >= MIN_BACK_FRONT)
    return ok, {"success": success, "by_mode": by_mode,
                "mean_steps_to_stand": float(np.mean(won)) if won else None}


def write_gate(folder, ok, metrics):
    checks = [metrics["success"] >= MIN_SUCCESS,
              metrics["by_mode"].get("back", 0.0) >= MIN_BACK_FRONT,
              metrics["by_mode"].get("front", 0.0) >= MIN_BACK_FRONT]
    data = {"pass": bool(ok), "score": sum(checks) / len(checks), "metrics": metrics}
    (Path(folder) / "gate.json").write_text(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--track", action="store_true", help="the run follows human clips")
    args = parser.parse_args()
    folder = Path(args.run)
    env_cls = GetUpTrackEnv if args.track else GetUpEnv
    venv = VecNormalize.load(folder / "vecnorm.pkl", DummyVecEnv([env_cls]))
    venv.training, venv.norm_reward = False, False
    model, env = PPO.load(folder / "model", device="cpu"), venv.venv.envs[0]
    tries = [m for m in GATE_MODES for _ in range(TRIES_PER_MODE)]
    ok, metrics = judge([run_try(venv, model, env, m) for m in tries])
    print("GET UP", "PASS" if ok else "FAIL", metrics)
    write_gate(folder, ok, metrics)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    exit_2_on_error(main)
