"""Speed-command walking environment."""
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football.walk_env import COMMAND_STEPS, WalkEnv


@pytest.fixture(scope="module")
def env():
    e = WalkEnv()
    e.reset(seed=0)
    return e


def test_gymnasium_checker_passes():
    check_env(WalkEnv(), skip_render_check=True)


def test_command_is_part_of_the_observation():
    e = WalkEnv()
    obs, _ = e.reset(seed=1)
    cmd = np.array([e.command[0], 0.0, e.command[1]])
    assert np.allclose(obs[-e.nu - 5:-e.nu - 2], cmd)
    assert np.allclose(obs[-e.nu - 2:-e.nu], [np.sin(2 * np.pi * e.phase),
                                              np.cos(2 * np.pi * e.phase)])


def test_ball_is_not_in_the_way():
    e = WalkEnv()
    e.reset(seed=2)
    assert np.linalg.norm(e._ball_pos()[:2]) > 50.0


def test_standing_for_a_second_does_not_fall(env):
    env.reset(seed=3)
    env.command = (0.0, 0.0)
    for _ in range(50):
        _, reward, done, *_ = env.step(np.zeros(env.nu))
        assert not done
    assert reward > 3.0              # standing ordered-to-stand pays well


def test_both_feet_touch_the_floor_at_start(env):
    env.reset(seed=4)
    for _ in range(3):
        env.step(np.zeros(env.nu))
    assert env._feet_on_ground() == [True, True]


def test_tilting_past_70_degrees_ends_the_episode():
    e = WalkEnv()
    e.reset(seed=5)
    tilt = np.radians(80)
    e.data.qpos[3:7] = [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]
    _, _, done, *_ = e.step(np.zeros(e.nu))
    assert done


def test_command_changes_every_few_seconds():
    e = WalkEnv()
    e.reset(seed=6)
    seen = {e.command}
    for _ in range(COMMAND_STEPS * 6):
        _, _, done, trunc, _ = e.step(np.zeros(e.nu))
        seen.add(e.command)
        if done:
            e.reset()
    assert len(seen) > 1
