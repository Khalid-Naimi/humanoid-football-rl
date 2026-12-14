"""Football game (Gymnasium) checks."""
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football.env import FootballEnv


def test_passes_gymnasium_checker():
    check_env(FootballEnv(stage=3), skip_render_check=True)


def test_reset_is_seeded_and_finite():
    a, _ = FootballEnv().reset(seed=3)
    b, _ = FootballEnv().reset(seed=3)
    assert np.allclose(a, b) and np.all(np.isfinite(a))


def test_random_episode_has_no_nan():
    env = FootballEnv()
    env.reset(seed=0)
    for _ in range(200):
        obs, reward, term, trunc, _ = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
        if term or trunc:
            env.reset()


def test_falling_ends_episode():
    env = FootballEnv()
    env.reset(seed=0)
    env.unwrapped.data.qpos[2] = 0.3
    _, reward, term, _, _ = env.step(np.zeros(env.action_space.shape))
    assert term and reward < 0


def test_scoring_ends_episode_with_big_reward():
    env = FootballEnv(stage=3)
    env.reset(seed=0)
    env.unwrapped.put_ball((15.5, 0.0, 0.11), (0.0, 0.0, 0.0))
    _, reward, term, _, info = env.step(np.zeros(env.action_space.shape))
    assert term and info["goal"] and reward > 50


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_every_stage_runs(stage):
    env = FootballEnv(stage=stage)
    env.reset(seed=1)
    for _ in range(5):
        env.step(env.action_space.sample())


def test_ball_out_ends_episode_with_penalty():
    env = FootballEnv(stage=2)
    env.reset(seed=0)
    env.unwrapped.put_ball((0.0, 11.0, 0.11), (0.0, 0.0, 0.0))
    _, reward, term, trunc, info = env.step(np.zeros(env.action_space.shape))
    assert (term or trunc) and info["ball_out"] and reward < 0.5


def test_player_leaving_pitch_ends_episode():
    env = FootballEnv(stage=1)
    env.reset(seed=0)
    env.unwrapped.data.qpos[:2] = [0.0, 12.5]
    _, _, term, trunc, info = env.step(np.zeros(env.action_space.shape))
    assert (term or trunc) and info["player_out"]


def test_stage_zero_ignores_boundaries():
    env = FootballEnv(stage=0)
    env.reset(seed=0)
    env.unwrapped.put_ball((0.0, 11.0, 0.11), (0.0, 0.0, 0.0))
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert not info["ball_out"]
