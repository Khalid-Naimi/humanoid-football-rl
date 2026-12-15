"""Pass/fail check for the kick-tracking policy (exit 0 pass, 1 fail).

  python scripts/gate_kick_track.py --run runs/kick1

20 starts at the beginning of the clip + 20 random starts (foot speed is measured on the full kicks only). Pass needs: 95% of
tries finish without falling, mean joint error <= 0.15 rad, and the kicking
foot reaches 55% of the reference foot speed.
(Hand-back to the walker is not tested yet: needs the fast walker.)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from humanoid_football.gate_util import exit_2_on_error
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.kick_env import KickEnv

TRIES = 40
MIN_COMPLETION, MAX_ERROR, MIN_SPEED_RATIO = 0.95, 0.15, 0.55


def run_try(venv, model, env, start):
    """One kick from clip step `start` (None = random)."""
    obs = venv.reset()
    if start is not None:
        env.reset(options={"start": start})
        obs = venv.normalize_obs(env._observe(env.last_action)[None])
    errors, speeds, refs, completed = [], [], [], True
    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, info = venv.step(action)
        errors.append(info[0]["joint_error"])
        speeds.append(info[0]["kick_foot_speed"])
        refs.append(info[0]["ref_foot_speed"])
        if info[0]["fell"]:
            completed = False
        if done[0]:
            break
    return {"completed": completed, "from_start": start == 0,
            "joint_error": float(np.mean(errors)),
            "peak_speed": max(speeds), "ref_peak_speed": max(refs)}


def judge(rollouts):
    """(passed, metrics) from a list of try results."""
    completion = float(np.mean([r["completed"] for r in rollouts]))
    error = float(np.mean([r["joint_error"] for r in rollouts]))
    kicks = [r for r in rollouts if r["completed"] and r.get("from_start", True)]
    ratio = float(np.mean([r["peak_speed"] / max(r["ref_peak_speed"], 1e-6)
                           for r in kicks])) if kicks else 0.0
    ok = (completion >= MIN_COMPLETION and error <= MAX_ERROR
          and ratio >= MIN_SPEED_RATIO)
    return ok, {"completion": completion, "joint_error": error, "speed_ratio": ratio}


def write_gate(folder, ok, metrics):
    checks = [metrics["completion"] >= MIN_COMPLETION,
              metrics["joint_error"] <= MAX_ERROR,
              metrics["speed_ratio"] >= MIN_SPEED_RATIO]
    data = {"pass": bool(ok), "score": sum(checks) / len(checks), "metrics": metrics}
    (Path(folder) / "gate.json").write_text(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    folder = Path(parser.parse_args().run)
    venv = VecNormalize.load(folder / "vecnorm.pkl", DummyVecEnv([KickEnv]))
    venv.training, venv.norm_reward = False, False
    model, env = PPO.load(folder / "model", device="cpu"), venv.venv.envs[0]
    starts = [0] * (TRIES // 2) + [None] * (TRIES // 2)
    ok, metrics = judge([run_try(venv, model, env, s) for s in starts])
    print("KICK TRACKING", "PASS" if ok else "FAIL", metrics)
    write_gate(folder, ok, metrics)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    exit_2_on_error(main)
