"""Reward rules from the research (see DESIGN.md)."""
import numpy as np
import pytest

from humanoid_football import rewards


def test_kick_reward_is_capped_at_6_m_per_s():
    fast = rewards.kick_reward((20.0, 0, 0), (0, 0, 0), (10.0, 0, 0))
    capped = rewards.kick_reward((6.0, 0, 0), (0, 0, 0), (10.0, 0, 0))
    assert fast == pytest.approx(capped)


def test_kick_reward_zero_when_ball_goes_away():
    assert rewards.kick_reward((-3.0, 0, 0), (0, 0, 0), (10.0, 0, 0)) == 0.0


def test_smooth_actions_cost_nothing_and_jerky_cost_more():
    same = np.full(5, 0.3)
    assert rewards.smoothness_penalty(same, same) == 0.0
    assert rewards.smoothness_penalty(same, -same) > 0.0


def test_step_reward_subtracts_smoothness():
    base = rewards.step_reward(0, 2.0, 0.0, 0.0, 0.0)
    assert rewards.step_reward(0, 2.0, 0.0, 0.0, 0.5) == base - 0.5
