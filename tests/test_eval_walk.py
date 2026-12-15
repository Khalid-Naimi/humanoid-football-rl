"""The walking check writes gate.json and judges orders correctly."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import eval_walk  # noqa: E402


def episode(speed, yaw=0.0, lift=0.08, steps=1000, flight=False):
    down = np.tile([True, True], (steps, 1))
    down[::25, 0] = False                      # one foot lifts every 0.5 s
    if flight:
        down[:, :] = False
    return {"fwd": [speed] * steps, "yaw": [yaw] * steps,
            "lift": [lift] * steps, "down": down.tolist()}


def test_good_walk_passes():
    text, ok = eval_walk.judge((0.5, 0.0), [episode(0.5)] * 3)
    assert ok and "PASS" in text


def test_a_fall_fails_the_order():
    text, ok = eval_walk.judge((0.5, 0.0), [episode(0.5), None])
    assert not ok and "fall rate 50%" in text


def test_too_slow_fails():
    _, ok = eval_walk.judge((1.0, 0.0), [episode(0.6)] * 3)
    assert not ok


def test_standing_order_only_checks_speed_and_falls():
    _, ok = eval_walk.judge((0.0, 0.0), [episode(0.0, lift=0.0)] * 3)
    assert ok


def test_wrong_turn_rate_fails():
    _, ok = eval_walk.judge((0.5, 0.4), [episode(0.5, yaw=0.0)] * 3)
    assert not ok


def test_gate_json_holds_pass_flag_and_score(tmp_path):
    eval_walk.write_gate(tmp_path, [{"pass": True}, {"pass": False}])
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["pass"] is False and data["score"] == 0.5
