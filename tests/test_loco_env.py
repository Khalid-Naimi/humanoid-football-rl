"""Locomotion stage: run to 2 m/s, back-pedal, side-step, turn, stop; pushes; random physics."""
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football import loco_env as le
from humanoid_football.loco_env import LocoEnv
from humanoid_football.walk_env import WalkEnv


@pytest.fixture(scope="module")
def env():
    e = LocoEnv()
    e.reset(seed=0)
    return e


def test_gymnasium_checker_passes():
    check_env(LocoEnv(), skip_render_check=True)


def test_same_observation_size_as_the_walker_so_weights_can_be_reused():
    assert LocoEnv().observation_space.shape == WalkEnv().observation_space.shape


def test_order_is_forward_side_turn_in_the_observation():
    e = LocoEnv()
    obs, _ = e.reset(seed=1, options={"command": (1.5, -0.3, 0.2)})
    assert np.allclose(obs[-e.nu - 5:-e.nu - 2], [1.5, -0.3, 0.2])


def test_commands_cover_all_moves_and_stay_in_range():
    rng = np.random.default_rng(0)
    cmds = np.array([le.sample_loco_command(rng) for _ in range(4000)])
    assert cmds[:, 0].min() >= -le.MAX_BACK and cmds[:, 0].max() <= le.MAX_RUN
    assert np.abs(cmds[:, 1]).max() <= le.MAX_SIDE and np.abs(cmds[:, 2]).max() <= le.MAX_TURN
    assert (cmds[:, 0] > 1.8).sum() > 50            # running
    assert (cmds[:, 0] < -0.2).sum() > 200          # back-pedalling
    assert (np.abs(cmds[:, 1]) > 0.2).sum() > 200   # side-stepping
    stand = np.mean(np.all(cmds == 0.0, axis=1))
    assert 0.1 < stand < 0.3


def test_fast_orders_have_small_turns_and_side_steps():
    rng = np.random.default_rng(1)
    cmds = np.array([le.sample_loco_command(rng) for _ in range(4000)])
    fast = cmds[cmds[:, 0] > 1.8]
    assert np.abs(fast[:, 2]).max() <= 0.3 and np.abs(fast[:, 1]).max() <= 0.2


def test_stand_episode_always_stands():
    rng = np.random.default_rng(2)
    assert all(le.sample_loco_command(rng, always_stand=True) == (0.0, 0.0, 0.0)
               for _ in range(20))


def test_stride_clock_gets_faster_with_speed():
    assert le.loco_freq(0.3) == pytest.approx(0.9)
    assert le.loco_freq(1.0) < le.loco_freq(2.0) == pytest.approx(1.4)


def test_flight_is_allowed_only_when_running(env):
    env.command = (2.0, 0.0, 0.0)
    assert env._no_fly([False, False]) == 0.0 and env._gait_reward([False, False]) == 0.0
    env.command = (0.8, 0.0, 0.0)
    assert env._no_fly([False, False]) > 0.0


def test_reference_gait_only_for_walking_forward(env):
    env.command = (-0.5, 0.0, 0.0)
    assert env._reference_reward() == 0.0
    env.command = (1.0, 0.0, 0.0)
    assert env._reference_reward() > 0.0


def test_motor_torque_falls_with_joint_speed():
    e = LocoEnv(randomize=False)
    e.reset(seed=0)
    e.data.qvel[e._dof[e._names.index("knee_y_l")]] = 15.0     # half the no-load speed
    e.step(np.zeros(e.nu))
    knee = e._names.index("knee_y_l")
    assert e.model.actuator_forcerange[knee, 1] == pytest.approx(
        e._base_force[knee, 1] * 0.5, rel=0.05)
    assert e.model.actuator_forcerange[knee, 0] == pytest.approx(
        -e.model.actuator_forcerange[knee, 1])


def test_motor_torque_never_drops_to_zero():
    e = LocoEnv(randomize=False)
    e.reset(seed=0)
    e.data.qvel[e._dof] = 100.0
    e._limit_torque()
    assert np.all(e.model.actuator_forcerange[:, 1] >= 0.09 * e._base_force[:, 1])


def test_one_step_delay_applies_the_previous_action():
    e = LocoEnv(randomize=False)
    e.reset(seed=0)
    e._delay = 1
    e._pending = np.zeros(e.nu)
    e.step(np.ones(e.nu))
    knee = e._names.index("knee_y_l")
    assert e.data.ctrl[knee] == pytest.approx(e.default_pos[knee])    # still the old target
    e.step(np.zeros(e.nu))
    assert e.data.ctrl[knee] > e.default_pos[knee] + 0.3             # the first action lands


def test_push_gives_a_short_horizontal_force_then_stops(monkeypatch):
    monkeypatch.setattr(le, "PUSH_FIRST", 5)
    e = LocoEnv(randomize=False)
    e.reset(seed=0, options={"push": 300.0})
    seen = []
    for _ in range(400):
        _, _, done, truncated, _ = e.step(np.zeros(e.nu))
        seen.append(np.linalg.norm(e.data.xfrc_applied[e.pelvis][:2]))
        if done or truncated:
            break
    assert max(seen) > 80.0 and min(seen) == 0.0
    assert e.data.xfrc_applied[e.pelvis][2] == 0.0
    assert sum(f > 0 for f in seen) == le.PUSH_STEPS         # one shove only


def test_no_push_without_the_option_when_not_randomising():
    e = LocoEnv(randomize=False)
    e.reset(seed=0)
    for _ in range(300):
        e.step(np.zeros(e.nu))
        assert np.all(e.data.xfrc_applied[e.pelvis] == 0.0)


def test_random_physics_stays_in_bounds_and_is_restored():
    e = LocoEnv()
    base_mass = e.model.body_mass.copy()
    for seed in range(30):
        e.reset(seed=seed)
        ratio = e.model.body_mass[e._robot_bodies] / base_mass[e._robot_bodies]
        assert np.allclose(ratio, ratio[0], rtol=1e-6)
        assert le.MASS_RANGE[0] - 1e-9 <= ratio[0] <= le.MASS_RANGE[1] + 1e-9
        fr = e.model.geom_friction[e.floor][0] / e._base_floor_friction
        assert le.FRICTION_RANGE[0] - 1e-9 <= fr <= le.FRICTION_RANGE[1] + 1e-9
        kp = e.model.actuator_biasprm[0, 1] / e._base_bias[0, 1]
        assert le.GAIN_RANGE[0] - 1e-9 <= kp <= le.GAIN_RANGE[1] + 1e-9
    plain = LocoEnv(randomize=False)
    plain.reset(seed=3)
    assert np.allclose(plain.model.body_mass, base_mass)
    assert plain.model.geom_friction[plain.floor][0] == pytest.approx(
        plain._base_floor_friction)


def test_randomisation_actually_varies_between_episodes():
    e = LocoEnv()
    masses = []
    for seed in range(10):
        e.reset(seed=seed)
        masses.append(e.model.body_mass[e._robot_bodies][0])
    assert len(set(np.round(masses, 6))) > 5


def test_gate_options_set_the_order_and_turn_randomisation_off():
    e = LocoEnv()
    e.reset(seed=0, options={"command": (2.0, 0.0, 0.0), "randomize": False})
    assert e.command == (2.0, 0.0, 0.0)
    assert np.allclose(e.model.body_mass, e._base_mass)
    assert e._delay == 0


def test_clock_matches_the_walker_up_to_one_m_per_s():
    from humanoid_football import walk_rewards as wr
    for speed in (0.0, 0.3, 0.6, 1.0):
        assert le.loco_freq(speed) == pytest.approx(wr.gait_freq(speed))


def test_walking_gait_terms_fade_out_between_walk_and_run():
    assert le.gait_weight(1.0) == 1.0 and le.gait_weight(2.0) == 0.0
    assert 0.0 < le.gait_weight(1.4) < 1.0


def test_speed_reward_is_wider_for_fast_orders(env):
    env.command = (2.0, 0.0, 0.0)
    near = env._speed_reward([1.8, 0.0], 0.0, [2.0, 0.0], 0.0)
    slow = env._speed_reward([1.0, 0.0], 0.0, [2.0, 0.0], 0.0)
    assert near > slow > 0.1
    env.command = (0.5, 0.0, 0.0)
    assert env._speed_reward([0.5, 0.0], 0.0, [0.5, 0.0], 0.0) > \
        env._speed_reward([0.0, 0.0], 0.0, [0.5, 0.0], 0.0)


def test_feet_friction_is_randomised_with_the_floor():
    e = LocoEnv()
    values = set()
    for seed in range(8):
        e.reset(seed=seed)
        ratio = e.model.geom_friction[e._soles, 0] / e._base_sole_friction
        assert np.allclose(ratio, ratio[0])
        assert le.FRICTION_RANGE[0] - 1e-9 <= ratio[0] <= le.FRICTION_RANGE[1] + 1e-9
        values.add(round(float(ratio[0]), 4))
    assert len(values) > 4
    e.reset(seed=0, options={"randomize": False})
    assert np.allclose(e.model.geom_friction[e._soles, 0], e._base_sole_friction)


def test_observation_shows_the_newest_action_even_with_delay():
    e = LocoEnv(randomize=False)
    e.reset(seed=0)
    e._delay = 1
    action = np.full(e.nu, 0.25)
    obs, *_ = e.step(action)
    assert np.allclose(obs[-e.nu:], action)


@pytest.fixture
def gait_file(tmp_path):
    from humanoid_football import gait_lib as gl
    speeds, periods = np.array([0.6, 1.0, 2.0]), np.array([1.1, 0.9, 0.7])
    q = np.zeros((3, gl.PHASE_STEPS, 34))
    gl.save(tmp_path / "gait.npz", speeds, periods, q)
    return tmp_path / "gait.npz"


def test_forward_orders_follow_a_human_stride_when_a_library_exists(gait_file):
    e = LocoEnv(gait_path=gait_file)
    e.reset(seed=0, options={"command": (1.0, 0.0, 0.0)})
    e._cycle = e._gait.pick(1.0, e.np_random)
    assert e._cycle["speed"] == pytest.approx(1.0)
    e.phase = 0.3
    near = e._reference_reward()
    e.data.qpos[7:7 + e.nu] += 1.0
    assert 0.0 < e._reference_reward() < near <= 3.0 + 1e-9


def test_no_human_stride_for_standing_back_or_side_orders(gait_file):
    e = LocoEnv(gait_path=gait_file)
    for _ in range(60):
        e.reset(seed=_)
        if e.command[0] <= 0.3:
            assert e._cycle is None
        else:
            assert e._cycle is not None


def test_runs_without_a_gait_library():
    e = LocoEnv(gait_path=None)
    e.reset(seed=0, options={"command": (1.0, 0.0, 0.0)})
    assert e._cycle is None and e._reference_reward() >= 0.0
    e.step(np.zeros(e.nu))


def test_ordered_command_picks_the_matching_human_stride(gait_file):
    e = LocoEnv(gait_path=gait_file)
    e.reset(seed=0, options={"command": (2.0, 0.0, 0.0)})
    assert e._cycle["speed"] == pytest.approx(2.0)
