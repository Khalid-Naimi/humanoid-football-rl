"""Get-up environment: starts lying down, must stand and stay up."""
import mujoco
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football import getup_rewards as gr
from humanoid_football.getup_env import (EPISODE_STEPS, HOLD_STEPS, MODES, MODE_WEIGHTS,
                                         GetUpEnv)


def _torso_axes(env):
    return env.data.xmat[env.torso].reshape(3, 3)


def test_gymnasium_checker_passes():
    check_env(GetUpEnv(), skip_render_check=True)


@pytest.mark.parametrize("mode,axis,sign", [("back", 0, 1), ("front", 0, -1)])
def test_back_and_front_starts_lie_on_the_right_side(mode, axis, sign):
    env = GetUpEnv()
    for seed in range(3):
        env.reset(seed=seed, options={"mode": mode, "assist": 0.0})
        chest_up = _torso_axes(env)[2, axis]       # z component of the chest direction
        assert sign * chest_up > 0.5
        assert env.data.xpos[env.pelvis][2] < 0.5


def test_side_start_lies_on_the_side():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "side"})
    assert abs(env._upright()) < 0.4            # torso is flat, not upright
    assert env.data.xpos[env.pelvis][2] < 0.5


def test_stand_start_is_standing_tall():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "stand"})
    assert env.data.xpos[env.pelvis][2] > 0.85
    assert gr.is_standing(env.data.xpos[env.pelvis][2],
                          env.data.xpos[env._body("head")][2], env._upright())


def test_every_mode_starts_without_nan_or_instant_end():
    env = GetUpEnv()
    for mode in MODES:
        obs, _ = env.reset(seed=4, options={"mode": mode})
        assert np.all(np.isfinite(obs))
        for _ in range(10):
            obs, reward, terminated, truncated, _ = env.step(np.zeros(env.nu))
            assert np.isfinite(reward) and np.all(np.isfinite(obs))
            assert not terminated and not truncated


def test_lying_robot_is_not_standing_and_scores_low():
    env = GetUpEnv()
    env.reset(seed=1, options={"mode": "back", "assist": 0.0})
    _, reward, _, _, info = env.step(np.zeros(env.nu))
    assert not info["standing"] and info["held"] == 0
    assert reward < 3.0


def test_standing_for_two_seconds_is_a_success_and_ends_the_episode():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "stand", "assist": 0.0})
    _, _, _, truncated, info = env.step(np.zeros(env.nu))
    assert info["standing"] and info["held"] == 1 and not truncated
    env.held = HOLD_STEPS - 1                  # two seconds minus one step of standing
    _, _, terminated, truncated, info = env.step(np.zeros(env.nu))
    assert info["success"] and truncated and not terminated


def test_falling_back_down_resets_the_standing_timer():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    env.held = 50
    _, _, _, _, info = env.step(np.zeros(env.nu))
    assert info["held"] == 0 and not info["success"]


def test_episode_is_eight_seconds_long():
    assert EPISODE_STEPS == 400
    env = GetUpEnv()
    env.reset(seed=2, options={"mode": "back", "assist": 0.0})
    steps, truncated = 0, False
    while not truncated and steps < 1000:
        _, _, _, truncated, _ = env.step(np.zeros(env.nu))
        steps += 1
    assert steps == EPISODE_STEPS


def test_a_full_action_moves_a_joint_much_further_than_the_walker():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "stand"})
    env.step(np.ones(env.nu))
    knee = env._names.index("knee_y_l")
    assert abs(env.data.ctrl[knee] - env.default_pos[knee]) > 0.5


def test_help_force_stops_once_the_task_is_at_full_difficulty():
    env = GetUpEnv()
    env.reset(seed=0, options={"mode": "stand", "assist": 0.6})
    env.data.qpos[2] = 0.6                           # lower the pelvis: mid height
    mujoco.mj_forward(env.model, env.data)
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis][2] > 100.0
    env._difficulty.value = 1.0                      # lying help has faded away completely
    env.reset(seed=1, options={"mode": "back", "assist": 0.6})
    env.step(np.zeros(env.nu))
    assert env.data.xfrc_applied[env.pelvis][2] == 0.0


def test_gate_options_turn_the_help_off():
    env = GetUpEnv()
    env.reset(seed=3, options={"mode": "stand", "assist": 0.0})
    assert env.assist == 0.0


def test_observation_has_the_declared_size():
    env = GetUpEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape


def test_squat_start_is_half_way_up_not_lying_and_not_standing():
    env = GetUpEnv()
    heights = []
    for seed in range(5):
        env.reset(seed=seed, options={"mode": "squat", "assist": 0.0})
        z = env.data.xpos[env.pelvis][2]
        heights.append(z)
        assert 0.3 < z < 0.75 and env._upright() > 0.3
        assert not gr.is_standing(z, env.data.xpos[env._body("head")][2], env._upright())
    assert len(set(np.round(heights, 3))) > 1      # noise differs per start


def test_squat_is_in_the_random_mix():
    assert "squat" in MODES and abs(sum(MODE_WEIGHTS) - 1.0) < 1e-9


def test_full_actions_reach_the_joint_limits_and_zero_is_the_default_pose():
    env = GetUpEnv()
    low, high = env._ctrl_low, env._ctrl_high
    body = np.array([not n.startswith("neck") for n in env._names])      # the neck is capped
    up, down = env._ctrl_target(np.ones(env.nu)), env._ctrl_target(-np.ones(env.nu))
    assert np.allclose(np.clip(up, low, high)[body], high[body])
    assert np.allclose(np.clip(down, low, high)[body], low[body])
    assert np.allclose(env._ctrl_target(np.zeros(env.nu)), np.clip(env.default_pos, low, high))


def test_neck_moves_only_a_little_even_with_full_actions():
    from humanoid_football.getup_env import NECK_REACH
    env = GetUpEnv(ref_path=None)
    neck = [i for i, n in enumerate(env._names) if n.startswith("neck")]
    assert len(neck) == 3
    for sign in (1.0, -1.0):
        target = env._ctrl_target(np.full(env.nu, sign))
        assert np.all(np.abs(target[neck] - env._ctrl_offset[neck]) <= NECK_REACH + 1e-9)


def test_getting_up_sooner_pays_more_and_waiting_costs():
    assert gr.stand_bonus(20) > gr.stand_bonus(200) > gr.stand_bonus(399) >= 0.0
    assert gr.stand_bonus(400) == 0.0
    assert gr.TIME_COST > 0.0


def test_bonus_is_paid_once_when_first_standing_and_time_cost_stops_then():
    env = GetUpEnv(ref_path=None)
    env.reset(seed=0, options={"mode": "stand", "assist": 0.0})
    paid = []
    for _ in range(30):
        _, reward, _, _, info = env.step(np.zeros(env.nu))
        paid.append(reward)
    assert env.first_stand_step is not None and env.first_stand_step <= 12
    assert max(paid) > min(paid) + 0.5 * gr.stand_bonus(env.first_stand_step)    # one big payment


def test_lying_robot_pays_the_time_cost_every_step():
    env = GetUpEnv(ref_path=None)
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    _, _, _, _, info = env.step(np.zeros(env.nu))
    assert env.first_stand_step is None and info["time_cost"] == gr.TIME_COST
