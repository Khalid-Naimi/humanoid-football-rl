"""The kick-tracking check judges completion, accuracy and foot speed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gate_kick_track as gate  # noqa: E402


def rollout(done=True, error=0.05, speed=8.0, ref=10.0):
    return {"completed": done, "joint_error": error, "peak_speed": speed,
            "ref_peak_speed": ref}


def test_good_kicker_passes():
    ok, metrics = gate.judge([rollout()] * 20)
    assert ok and metrics["completion"] == 1.0


def test_falling_too_often_fails():
    ok, metrics = gate.judge([rollout(done=False)] * 2 + [rollout()] * 18)
    assert not ok and metrics["completion"] == 0.9


def test_sloppy_tracking_fails():
    ok, _ = gate.judge([rollout(error=0.3)] * 20)
    assert not ok


def test_lazy_kick_fails():
    ok, metrics = gate.judge([rollout(speed=4.0)] * 20)
    assert not ok and metrics["speed_ratio"] < 0.7


def test_random_start_kicks_do_not_count_for_foot_speed():
    late = dict(rollout(speed=0.5), from_start=False)
    ok, metrics = gate.judge([rollout()] * 10 + [late] * 10)
    assert ok and metrics["speed_ratio"] == 0.8


def test_gate_json_has_pass_score_and_metrics(tmp_path):
    gate.write_gate(tmp_path, False, {"completion": 0.5, "joint_error": 0.2,
                                      "speed_ratio": 0.5})
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["pass"] is False and 0 <= data["score"] <= 1


def test_a_flailing_foot_from_a_fall_does_not_count_as_a_fast_kick():
    ok, metrics = gate.judge([rollout(done=False, speed=30.0)] * 20)
    assert not ok and metrics["speed_ratio"] == 0.0
