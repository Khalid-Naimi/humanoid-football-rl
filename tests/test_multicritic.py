"""Multi-critic PPO (HoST): one value estimate per reward group, advantages added after scaling."""
import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football import multicritic as mc
from humanoid_football.host_getup_env import HostGetUpEnv


def test_gae_matches_a_hand_computed_two_step_case():
    rewards = np.array([[[1.0]], [[2.0]]])            # (steps, envs, groups)
    values = np.array([[[0.5]], [[1.0]]])
    starts = np.zeros((2, 1))
    adv, ret = mc.group_gae(rewards, values, starts, np.array([[3.0]]), np.zeros(1), 0.9, 0.5)
    delta1 = 2.0 + 0.9 * 3.0 - 1.0
    delta0 = 1.0 + 0.9 * 1.0 - 0.5
    assert adv[1, 0, 0] == pytest.approx(delta1)
    assert adv[0, 0, 0] == pytest.approx(delta0 + 0.9 * 0.5 * delta1)
    assert np.allclose(ret, adv + values)


def test_gae_does_not_leak_across_an_episode_start():
    rewards = np.array([[[1.0]], [[100.0]]])
    values = np.zeros((2, 1, 1))
    starts = np.array([[0.0], [1.0]])                 # step 1 begins a new episode
    adv, _ = mc.group_gae(rewards, values, starts, np.zeros((1, 1)), np.zeros(1), 0.99, 0.95)
    assert adv[0, 0, 0] == pytest.approx(1.0)


def test_groups_are_normalised_then_added_with_their_weights():
    adv = np.stack([np.arange(10.0), 100.0 * np.arange(10.0)], axis=-1)[:, None, :]
    mixed = mc.combine_advantages(adv, np.array([1.0, 1.0]))
    assert mixed.shape == (10, 1)
    one_only = mc.combine_advantages(adv, np.array([1.0, 0.0]))
    assert np.corrcoef(mixed.ravel(), one_only.ravel())[0, 1] > 0.99
    small = mc.combine_advantages(adv, np.array([0.1, 1.0]))
    assert abs(mixed).max() > 0 and small.shape == mixed.shape


def test_return_scaler_divides_each_group_by_its_own_spread():
    scaler = mc.ReturnScaler(2, 0.99)
    rng = np.random.default_rng(0)
    scaled = None
    for _ in range(300):
        raw = rng.normal(size=(4, 2)) * np.array([1.0, 50.0])
        scaled = scaler(raw, np.zeros(4, dtype=bool))
    assert abs(scaled[:, 1]).max() < 10 * abs(scaled[:, 0]).max() + 5     # no 50x gap left


def _tiny_algorithm():
    env = VecNormalize(DummyVecEnv([HostGetUpEnv, HostGetUpEnv]), norm_reward=False)
    return mc.MultiCriticPPO("MlpPolicy", env, device="cpu", n_steps=16, batch_size=16,
                             n_epochs=1, verbose=0,
                             policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}}), env


def test_policy_has_one_value_per_reward_group():
    model, env = _tiny_algorithm()
    import torch
    values = model.policy.predict_values(torch.zeros((3, env.observation_space.shape[0])))
    assert tuple(values.shape) == (3, mc.N_GROUPS)


def test_training_runs_saves_and_loads_for_acting(tmp_path):
    model, env = _tiny_algorithm()
    model.learn(64)
    model.save(tmp_path / "m")
    from stable_baselines3 import PPO
    loaded = PPO.load(tmp_path / "m", device="cpu")
    action, _ = loaded.predict(env.reset(), deterministic=True)
    assert action.shape == (2, 34)
    model2 = mc.MultiCriticPPO.load(tmp_path / "m", env=env, device="cpu")
    model2.learn(32, reset_num_timesteps=False)
