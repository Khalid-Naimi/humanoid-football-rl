"""Starting a stage from another run's weights: observation stats must adapt fast."""
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football.init_utils import COUNT_CAP, soften_stats
from humanoid_football.loco_env import LocoEnv


def test_new_slot_gets_a_sane_scale_and_old_stats_adapt_quickly():
    venv = VecNormalize(DummyVecEnv([LocoEnv]))
    rms = venv.obs_rms
    slot = venv.venv.envs[0].new_obs_slots()[0]
    rms.mean[slot], rms.var[slot], rms.count = 5.0, 1e-9, 80e6     # a walker that never saw this
    other = slot + 1
    keep_mean, keep_var = rms.mean[other], rms.var[other]
    soften_stats(venv, [slot])
    assert rms.mean[slot] == 0.0 and 0.05 < rms.var[slot] < 0.5
    assert rms.count == COUNT_CAP
    assert rms.mean[other] == keep_mean and rms.var[other] == keep_var


def test_count_is_never_raised():
    venv = VecNormalize(DummyVecEnv([LocoEnv]))
    venv.obs_rms.count = 10.0
    soften_stats(venv, [])
    assert venv.obs_rms.count == 10.0


def test_the_new_slot_is_the_sideways_order():
    env = LocoEnv()
    obs, _ = env.reset(seed=0, options={"command": (0.0, 0.7, 0.0)})
    slot = env.new_obs_slots()[0]
    assert obs[slot] == np.float64(0.7)
