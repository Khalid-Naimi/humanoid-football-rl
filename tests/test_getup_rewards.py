"""Rewards for getting up from the ground (HoST-style, simplified)."""
import numpy as np
import pytest

from humanoid_football import getup_rewards as gr


def test_height_reward_grows_with_height():
    low = gr.height_reward(0.2, 0.25)
    mid = gr.height_reward(0.6, 0.9)
    high = gr.height_reward(gr.STAND_PELVIS, gr.STAND_HEAD)
    assert low < mid < high
    assert high == pytest.approx(gr.HEIGHT_WEIGHT)


def test_kneeling_is_not_standing():
    kneeling = gr.height_reward(0.55, 1.05)
    assert kneeling < 0.7 * gr.HEIGHT_WEIGHT
    assert not gr.is_standing(0.55, 1.05, 1.0)


def test_standing_needs_height_and_upright():
    assert gr.is_standing(0.93, 1.50, 0.99)
    assert not gr.is_standing(0.93, 1.50, 0.5)
    assert not gr.is_standing(0.60, 1.50, 0.99)
    assert not gr.is_standing(0.93, 1.10, 0.99)


def test_upright_reward_prefers_standing_but_gives_a_hint_when_lying():
    standing = gr.upright_reward(1.0)
    lying = gr.upright_reward(0.0)
    assert standing == pytest.approx(gr.UPRIGHT_WEIGHT)
    assert 0.0 < lying < 0.25 * standing


def test_post_standing_reward_only_when_standing_and_still():
    still = gr.post_standing_reward(True, [0, 0, 0], [0, 0, 0], 0.0)
    moving = gr.post_standing_reward(True, [1.0, 0, 0], [0, 3.0, 0], 0.0)
    lying = gr.post_standing_reward(False, [0, 0, 0], [0, 0, 0], 0.0)
    assert still > moving > 0.0
    assert lying == 0.0


def test_post_standing_reward_prefers_the_default_pose():
    near = gr.post_standing_reward(True, [0, 0, 0], [0, 0, 0], 0.0)
    far = gr.post_standing_reward(True, [0, 0, 0], [0, 0, 0], 2.0)
    assert near > far


def test_feet_under_the_body_beat_feet_far_away():
    under = gr.support_reward(0.8, np.array([0.0, 0.0]), np.array([0.02, 0.0]))
    far = gr.support_reward(0.8, np.array([0.0, 0.0]), np.array([0.8, 0.0]))
    assert under > far
    assert gr.support_reward(0.3, np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 0.0


def test_assist_force_only_near_upright_and_mid_height():
    mass = 78.0
    full = gr.assist_force(0.6, mass, 0.95, 0.6)
    assert full == pytest.approx(0.6 * mass * 9.81)
    assert gr.assist_force(0.6, mass, 0.5, 0.6) == 0.0      # tipped over: no help
    assert gr.assist_force(0.6, mass, 0.95, 0.2) == 0.0     # on the floor: no lifting
    assert gr.assist_force(0.6, mass, 0.95, 0.92) == 0.0    # already standing
    assert gr.assist_force(0.0, mass, 0.95, 0.6) == 0.0


def test_assist_level_is_zero_for_half_of_the_episodes():
    rng = np.random.default_rng(0)
    levels = [gr.sample_assist(rng) for _ in range(2000)]
    zeros = sum(level == 0.0 for level in levels) / len(levels)
    assert 0.4 < zeros < 0.6
    assert max(levels) <= gr.MAX_ASSIST and min(levels) >= 0.0


def test_narrow_height_term_separates_sitting_from_standing_clearly():
    sitting = gr.height_reward(0.30, 0.74)
    almost = gr.height_reward(0.80, 1.35)
    assert gr.height_reward(gr.STAND_PELVIS, gr.STAND_HEAD) - almost < almost - sitting
    assert almost > 2 * sitting
