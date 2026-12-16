"""Pass/fail check for the get-up policy."""
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.getup_env import GetUpEnv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gate_getup as gate  # noqa: E402


def _results(back, front, side, rand):
    out = []
    for mode, wins in (("back", back), ("front", front), ("side", side), ("random", rand)):
        out += [{"mode": mode, "success": i < wins, "steps": 200} for i in range(10)]
    return out


def test_all_good_passes():
    ok, metrics = gate.judge(_results(10, 10, 10, 10))
    assert ok and metrics["success"] == 1.0


def test_one_weak_side_fails_even_with_a_good_average():
    ok, metrics = gate.judge(_results(10, 5, 10, 10))      # 87.5% overall, front 50%
    assert not ok
    assert metrics["by_mode"]["front"] == 0.5


def test_low_overall_success_fails():
    ok, _ = gate.judge(_results(8, 8, 8, 8))
    assert not ok


def test_time_to_stand_is_reported_for_successes_only():
    results = _results(10, 10, 10, 10)
    results[0]["steps"] = 240
    _, metrics = gate.judge(results)
    assert metrics["mean_steps_to_stand"] == (39 * 200 + 240) / 40


def test_write_gate_file_has_pass_score_and_metrics(tmp_path):
    ok, metrics = gate.judge(_results(10, 10, 10, 10))
    gate.write_gate(tmp_path, ok, metrics)
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["pass"] is True and data["score"] == 1.0 and "metrics" in data


class _Lazy:
    """A policy that does nothing."""

    def predict(self, obs, deterministic=True):
        return np.zeros((1, 34), dtype=np.float32), None


def test_a_lazy_robot_never_gets_up():
    venv = VecNormalize(DummyVecEnv([GetUpEnv]), training=False, norm_reward=False)
    env = venv.venv.envs[0]
    result = gate.run_try(venv, _Lazy(), env, "back")
    assert result == {"mode": "back", "success": False, "steps": env.max_steps}


def test_a_slow_get_up_does_not_count_for_a_game():
    results = _results(10, 10, 10, 10)
    for r in results:
        r["steps"] = gate.MAX_GET_UP_STEPS + 1          # up, but later than 3 s + 2 s hold
    ok, metrics = gate.judge(results)
    assert not ok and metrics["success"] == 0.0
    for r in results:
        r["steps"] = gate.MAX_GET_UP_STEPS
    assert gate.judge(results)[0]
