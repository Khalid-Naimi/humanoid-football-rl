"""Kick-tracking environment: copy the reference kick with a residual action."""
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from humanoid_football.kick_env import KickEnv

CLIP = Path(__file__).resolve().parent.parent / "assets" / "kick_ref_r.npz"
pytestmark = pytest.mark.skipif(not CLIP.exists(), reason="run make_kick_ref.py first")


@pytest.fixture(scope="module")
def env():
    return KickEnv()


def test_passes_the_gymnasium_checker():
    check_env(KickEnv(), skip_render_check=True)


def test_starts_on_the_reference_pose(env):
    env.reset(seed=1, options={"start": 0})
    err = np.abs(env.data.qpos[7:7 + env.nu] - env.ref_q(0)).max()
    assert err < 0.15
    assert np.linalg.norm(env.data.xpos[env.pelvis] - env.ref_pelvis(0)[0]) < 0.05


def test_reference_holds_then_blends_to_the_default_pose_after_the_clip(env):
    n = env.clip_steps
    assert np.allclose(env.ref_q(n - 1), env.ref_q_raw[-1])
    assert np.allclose(env.ref_q(n + 1000), env.default_pos)
    mid = env.ref_q(n + 10)
    assert not np.allclose(mid, env.ref_q_raw[-1]) and not np.allclose(mid, env.default_pos)


def test_episode_length_is_clip_plus_recovery_minus_the_start(env):
    env.reset(seed=2, options={"start": 40})
    assert env.max_steps == env.clip_steps + env.RECOVERY_STEPS - 40


def test_following_the_reference_exactly_stays_up_for_half_a_second(env):
    env.reset(seed=3, options={"start": 0})
    for _ in range(25):
        _, _, terminated, truncated, info = env.step(np.zeros(env.nu))
        assert not terminated
    assert info["joint_error"] < 0.35


def test_tracking_pays_more_than_flailing(env):
    rng = np.random.default_rng(0)
    env.reset(seed=4, options={"start": 10})
    good = np.mean([env.step(np.zeros(env.nu))[1] for _ in range(5)])
    env.reset(seed=4, options={"start": 10})
    bad = np.mean([env.step(rng.uniform(-1, 1, env.nu))[1] for _ in range(5)])
    assert good > bad + 1.0


def test_falling_ends_the_episode(env):
    env.reset(seed=5, options={"start": 0})
    env.data.qpos[2] -= 0.5
    _, _, terminated, _, info = env.step(np.zeros(env.nu))
    assert terminated and info["fell"]


def test_random_start_is_inside_the_clip(env):
    starts = {env.reset(seed=s)[1]["start"] for s in range(8)}
    assert all(0 <= s < env.clip_steps for s in starts) and len(starts) > 1


def test_observation_holds_the_next_reference_pose(env):
    obs, _ = env.reset(seed=6, options={"start": 30})
    assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
    first = 4 + env.nu + 6 + env.nu                    # after the body state
    assert np.allclose(obs[first:first + env.nu], env.ref_q(31))
