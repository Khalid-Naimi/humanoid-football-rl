"""Real human gait cycles (LAFAN1 walk, run, sprint) as the reference for the locomotion stage."""
import numpy as np
import pytest

from humanoid_football import gait_lib as gl


def fake_foot(rate=30, cycles=6, period=1.0, planted=0.07, air=0.25):
    """Left ankle height: planted half the stride, in the air the other half."""
    t = np.arange(int(cycles * period * rate)) / rate
    phase = (t / period) % 1.0
    return np.where(phase < 0.5, planted, air), t


def test_lift_offs_are_found_once_per_stride():
    z, _ = fake_foot()
    offs = gl.lift_offs(z, 0.10)
    assert len(offs) == 6 and np.all(np.diff(offs) == 30)


def test_cycles_keep_only_straight_forward_running_of_sane_length():
    rate = 30
    z, t = fake_foot(cycles=8)
    root = np.stack([1.5 * t, np.zeros_like(t), np.full_like(t, 0.9)], 1)
    facing = np.tile([1.0, 0.0], (len(t), 1))
    cycles = gl.find_cycles(z, root, rate, facing)
    assert len(cycles) == 7
    assert all(c["speed"] == pytest.approx(1.5, rel=0.05) and c["period"] == pytest.approx(1.0) for c in cycles)
    backwards = root.copy()
    backwards[:, 0] *= -1
    assert gl.find_cycles(z, backwards, rate, facing) == []
    turning = root.copy()
    turning[:, 1] = 0.5 * t ** 2
    assert len(gl.find_cycles(z, turning, rate, facing)) < len(cycles)  # the curve is cut out
    standing = np.tile(root[:1], (len(t), 1))
    assert gl.find_cycles(z, standing, rate, facing) == []


def test_resample_cycle_to_equal_phase_steps():
    q = np.stack([np.linspace(0, 1, 31), np.linspace(1, 2, 31)], 1)
    out = gl.resample_cycle(q, 11)
    assert out.shape == (11, 2) and out[0, 0] == 0 and out[-1, 0] == pytest.approx(1.0 - 1 / 11, abs=0.01)


@pytest.fixture
def library(tmp_path):
    speeds, periods = np.array([0.5, 1.0, 2.0, 3.0]), np.array([1.1, 0.9, 0.7, 0.55])
    q = np.stack([np.full((gl.PHASE_STEPS, 34), s) for s in speeds])
    q[:, :, 0] += np.linspace(0, 1, gl.PHASE_STEPS)           # so the phase matters
    path = tmp_path / "gait.npz"
    gl.save(path, speeds, periods, q)
    return gl.GaitLibrary(path)


def test_library_picks_a_cycle_near_the_wanted_speed(library):
    rng = np.random.default_rng(0)
    assert {library.pick(1.9, rng)["speed"] for _ in range(30)} == {2.0}
    assert {library.pick(10.0, rng)["speed"] for _ in range(30)} == {3.0}


def test_pose_interpolates_over_phase_and_wraps(library):
    cycle = library.pick(1.0, np.random.default_rng(0))
    start, mid = library.pose(cycle, 0.0), library.pose(cycle, 0.5)
    assert mid[0] - start[0] == pytest.approx(0.5, abs=0.03)
    assert library.pose(cycle, 1.0) == pytest.approx(library.pose(cycle, 0.0), abs=0.03)


def test_stride_frequency_grows_with_speed(library):
    assert library.frequency(0.5) < library.frequency(1.0) < library.frequency(3.0)


def test_error_reward_is_one_for_the_same_pose(library):
    cycle = library.pick(1.0, np.random.default_rng(0))
    q = library.pose(cycle, 0.3)
    assert library.reward(cycle, 0.3, q) == pytest.approx(gl.REF_WEIGHT)
    assert library.reward(cycle, 0.3, q + 0.5) < gl.REF_WEIGHT


def test_half_and_double_strides_are_dropped():
    cycles = [{"speed": 1.0, "period": p} for p in (1.0, 1.0, 1.0, 1.05, 0.5, 2.0)]
    kept = gl.drop_odd_periods(cycles)
    assert sorted(c["period"] for c in kept) == [1.0, 1.0, 1.0, 1.05]
