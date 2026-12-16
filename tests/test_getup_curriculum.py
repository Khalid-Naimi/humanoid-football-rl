"""Get-up curriculum: reference starts move from late to early, lying help fades."""
import numpy as np
import pytest

from humanoid_football import getup_curriculum as cur
from humanoid_football.getup_env import GetUpEnv
from tests.test_getup_ref import ref_file  # noqa: F401  (fixture)


def test_difficulty_starts_at_zero_and_stays_in_range():
    d = cur.Difficulty()
    assert d.value == 0.0
    for _ in range(1000):
        d.record(True)
    assert d.value == pytest.approx(1.0)


def test_difficulty_rises_only_after_a_full_window_of_good_results():
    d = cur.Difficulty()
    for _ in range(cur.WINDOW - 1):
        d.record(True)
    assert d.value == 0.0
    d.record(True)
    assert d.value == pytest.approx(cur.UP_STEP)


def test_difficulty_does_not_rise_when_most_tries_fail():
    d = cur.Difficulty()
    for i in range(cur.WINDOW * 5):
        d.record(i % 4 == 0)          # 25% success
    assert d.value == 0.0


def test_difficulty_window_restarts_after_a_step():
    d = cur.Difficulty()
    for _ in range(cur.WINDOW):
        d.record(True)
    first = d.value
    for _ in range(cur.WINDOW - 1):
        d.record(True)
    assert d.value == first


def test_start_range_is_late_part_at_zero_difficulty_and_everything_at_one():
    lo, hi = cur.ref_start_range(100, 0.0, full_range=False)
    assert hi == 90 and lo == pytest.approx(90 * (1 - cur.START_REACH), abs=1)
    assert cur.ref_start_range(100, 1.0, full_range=False) == (0, 90)
    assert cur.ref_start_range(100, 0.0, full_range=True) == (0, 90)


def test_start_range_is_never_empty():
    lo, hi = cur.ref_start_range(1, 0.0, full_range=False)
    assert 0 <= lo < hi


def test_lifting_help_fades_with_difficulty():
    mass = 78.0
    easy = cur.lift_force(0.6, 0.0, mass, 0.15)
    assert easy == pytest.approx(0.6 * mass * 9.81)
    assert cur.lift_force(0.6, 1.0, mass, 0.15) == 0.0
    assert 0.0 < cur.lift_force(0.6, 0.5, mass, 0.15) < easy


def test_lifting_help_never_lifts_a_robot_that_is_already_tall():
    assert cur.lift_force(0.6, 0.0, 78.0, 0.80) == 0.0
    assert cur.lift_force(0.0, 0.0, 78.0, 0.15) == 0.0


def test_env_reference_starts_follow_difficulty(ref_file):  # noqa: F811
    env = GetUpEnv(ref_path=ref_file)
    early = set()
    for seed in range(40):
        env._difficulty.value = 0.0
        env.reset(seed=seed, options={"mode": "ref"})
        early.add(env._ref[1] / len(env._ref[0]["q"]))
    late_share = np.mean([f >= 1 - cur.START_REACH - 0.05 for f in early])
    assert late_share > 0.5            # most starts are the late part (some use the full range)


def test_env_counts_reference_outcomes_and_reports_difficulty(ref_file):  # noqa: F811
    env = GetUpEnv(ref_path=ref_file)
    env.reset(seed=0, options={"mode": "ref"})
    env.step(np.zeros(env.nu))
    env.first_stand_step = 5            # pretend he stood up
    env.reset(seed=1, options={"mode": "ref"})
    assert list(env._difficulty.results) == [True]
    _, _, _, _, info = env.step(np.zeros(env.nu))
    assert "difficulty" in info


def test_env_ignores_lying_and_squat_episodes_for_difficulty():
    env = GetUpEnv(ref_path=None)
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    env.step(np.zeros(env.nu))
    env.reset(seed=1, options={"mode": "squat", "assist": 0.0})
    assert len(env._difficulty.results) == 0


def test_env_lying_help_pushes_the_pelvis_up_only_when_help_is_on():
    env = GetUpEnv(ref_path=None)
    env.reset(seed=0, options={"mode": "back", "assist": 0.6})
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis, 2] > 100.0
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis, 2] == 0.0
