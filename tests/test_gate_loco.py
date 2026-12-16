"""Pass/fail check for the locomotion stage."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gate_loco as gate  # noqa: E402


def rows(fwd=0.0, side=0.0, yaw=0.0, n=100):
    return {"fwd": [fwd] * n, "side": [side] * n, "yaw": [yaw] * n}


ORDER = {"name": "walk 1.0", "command": (1.0, 0.0, 0.0), "push": None,
         "speed_tol": 0.2, "max_fall": 0.0}


def test_good_walk_passes():
    text, ok = gate.judge(ORDER, [rows(fwd=1.05) for _ in range(5)])
    assert ok and "PASS" in text


def test_too_slow_fails():
    _, ok = gate.judge(ORDER, [rows(fwd=0.6) for _ in range(5)])
    assert not ok


def test_one_fall_fails_a_no_fall_order():
    _, ok = gate.judge(ORDER, [rows(fwd=1.0)] * 4 + [None])
    assert not ok


def test_push_orders_allow_some_falls_and_skip_speed():
    push = {"name": "push", "command": (0.0, 0.0, 0.0), "push": 250.0,
            "speed_tol": None, "max_fall": 0.10}
    _, ok = gate.judge(push, [rows()] * 19 + [None] * 1)
    assert ok
    _, ok = gate.judge(push, [rows()] * 15 + [None] * 5)
    assert not ok


def test_sideways_and_turn_errors_count():
    order = {"name": "side", "command": (0.0, 0.4, 0.0), "push": None,
             "speed_tol": 0.2, "max_fall": 0.0}
    assert gate.judge(order, [rows(side=0.38)] * 3)[1]
    assert not gate.judge(order, [rows(side=0.0)] * 3)[1]
    turn = {"name": "turn", "command": (0.0, 0.0, 0.8), "push": None,
            "speed_tol": 0.2, "max_fall": 0.0}
    assert not gate.judge(turn, [rows(yaw=0.2)] * 3)[1]


def test_all_fell_is_a_clear_fail():
    text, ok = gate.judge(ORDER, [None, None])
    assert not ok and "100%" in text


def test_every_order_has_the_fields_the_judge_needs():
    for order in gate.ORDERS:
        assert len(order["command"]) == 3 and "max_fall" in order and "speed_tol" in order


def test_write_gate_scores_the_share_of_passed_orders(tmp_path):
    gate.write_gate(tmp_path, [{"order": "a", "text": "", "pass": True},
                               {"order": "b", "text": "", "pass": False}])
    data = json.loads((tmp_path / "gate.json").read_text())
    assert data["pass"] is False and data["score"] == 0.5
