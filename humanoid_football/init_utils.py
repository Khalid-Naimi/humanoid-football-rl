"""Helpers for starting a stage from another run's weights (`train.py --init`)."""
import pickle
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

COUNT_CAP = 100_000         # samples the old observation stats are worth after a restart
NEW_SLOT_VARIANCE = 0.1     # about the spread of a +-0.5 order


def soften_stats(vecnorm, slots, count_cap=COUNT_CAP):
    """Make the old observation statistics adapt fast to the new stage.

    The walker never saw a sideways order (its slot was always 0, variance
    ~0), so a new value there would be scaled by a tiny number. The slot gets a
    normal spread, and the sample count is capped so new data takes over in
    a few updates instead of being drowned by 80M old samples.
    """
    stats = vecnorm.obs_rms
    for slot in slots:
        stats.mean[slot] = 0.0
        stats.var[slot] = NEW_SLOT_VARIANCE
    stats.count = min(stats.count, count_cap)


def new_ppo(venv, settings):
    """A fresh PPO brain on a normalised environment (the settings all stages share)."""
    return PPO("MlpPolicy", venv, device="cpu", verbose=1, tensorboard_log=None, gamma=0.99,
               gae_lambda=0.95, clip_range=0.2, ent_coef=0.001, **settings)


def widened_start(source, env, settings, count_cap=COUNT_CAP):
    """(model, vecnorm) for `env` that starts from an older run whose observation was shorter.

    The new numbers are at the end of the observation: their weights start at 0 (the
    old brain acts as before until they matter) and their statistics at mean 0,
    spread 1. Everything else is copied.
    """
    folder = Path(source)
    with open(folder / "vecnorm.pkl", "rb") as handle:
        old_stats = pickle.load(handle)
    old = PPO.load(folder / "model", device="cpu")
    venv = VecNormalize(env, norm_obs=True, norm_reward=True)
    model = new_ppo(venv, settings)
    state, old_state = model.policy.state_dict(), old.policy.state_dict()
    for key, tensor in state.items():
        before = old_state[key]
        if before.shape == tensor.shape:
            tensor.copy_(before)
        elif before.ndim == 2 and before.shape[0] == tensor.shape[0]:
            tensor.zero_()
            tensor[:, :before.shape[1]] = before
        else:
            raise ValueError(f"cannot widen {key}: {tuple(before.shape)} -> {tuple(tensor.shape)}")
    model.policy.load_state_dict(state)
    size = len(old_stats.obs_rms.mean)
    venv.obs_rms.mean[:size] = old_stats.obs_rms.mean
    venv.obs_rms.var[:size] = old_stats.obs_rms.var
    venv.obs_rms.count = min(old_stats.obs_rms.count, count_cap)
    venv.ret_rms = old_stats.ret_rms
    return model, venv
