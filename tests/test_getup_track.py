"""Clip-following get-up: the robot sees the human pose it should be at, and lying starts use a clip."""
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_football import init_utils
from humanoid_football import motion_retarget as mr
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.getup_track_env import TARGET_DIMS, GetUpTrackEnv
from tests.test_getup_ref import ref_file  # noqa: F401  (fixture)


def test_observation_is_the_old_one_plus_the_target_block(ref_file):  # noqa: F811
    old, new = GetUpEnv(ref_path=ref_file), GetUpTrackEnv(ref_path=ref_file)
    assert len(new._observe(np.zeros(new.nu))) == len(old._observe(np.zeros(old.nu))) + TARGET_DIMS


def test_without_a_clip_the_target_block_is_empty():
    env = GetUpTrackEnv(ref_path=None)
    obs, _ = env.reset(seed=0, options={"mode": "stand", "assist": 0.0})
    assert not np.any(obs[-TARGET_DIMS:])


@pytest.mark.parametrize("mode", ["back", "front"])
def test_lying_starts_get_a_clip_of_the_same_kind(ref_file, mode):  # noqa: F811
    env = GetUpTrackEnv(ref_path=ref_file)
    for seed in range(4):
        env.reset(seed=seed, options={"mode": mode, "assist": 0.0})
        motion, index = env._ref
        assert motion["kind"] == mode and 0 <= index < len(motion["q"])


def test_tumbled_start_uses_the_clip_of_the_way_he_really_lies(ref_file):  # noqa: F811
    env = GetUpTrackEnv(ref_path=ref_file)
    for seed in range(6):
        env.reset(seed=seed, options={"mode": "random", "assist": 0.0})
        if env._ref is not None:
            assert env._ref[0]["kind"] == mr.lying_kind(env._pelvis_rot())


def test_target_block_shows_the_clip_ahead_and_the_phase_moves(ref_file):  # noqa: F811
    env = GetUpTrackEnv(ref_path=ref_file)
    obs, _ = env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    first = obs[-TARGET_DIMS:].copy()
    assert first[0] == 1.0                      # a clip is shown
    for _ in range(10):
        obs, *_ = env.step(np.zeros(env.nu))
    later = obs[-TARGET_DIMS:]
    assert later[1] > first[1]                  # phase grew
    assert later[2] > first[2]                  # the clip rises (target pelvis height)


def test_standing_stays_the_aim_after_the_clip_ends(ref_file):  # noqa: F811
    env = GetUpTrackEnv(ref_path=ref_file)
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    motion, _ = env._ref
    env._ref = (motion, 10_000)
    block = env._target_block()
    assert block[1] == pytest.approx(1.0)
    assert np.allclose(block[3:6], env._ref_down(motion["pelvis_quat"][-1]))


def test_mimic_reward_counts_double(ref_file):  # noqa: F811
    plain, track = GetUpEnv(ref_path=ref_file), GetUpTrackEnv(ref_path=ref_file)
    for env in (plain, track):
        env.reset(seed=1, options={"mode": "back", "assist": 0.0})
        env._ref = (env._refs[0], 5)
    assert track.mimic_scale == 2.0
    assert track._mimic(track._pelvis_rot()) == pytest.approx(
        2.0 * plain._mimic(plain._pelvis_rot()), rel=1e-6)


def _tiny_model(env_cls, tmp_path, name):
    venv = VecNormalize(DummyVecEnv([lambda: env_cls(ref_path=None)]))
    model = PPO("MlpPolicy", venv, device="cpu", n_steps=32, batch_size=32,
                policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}})
    model.learn(64)
    folder = tmp_path / name
    folder.mkdir()
    model.save(folder / "model")
    venv.save(folder / "vecnorm.pkl")
    return folder, model, venv


def test_widened_start_keeps_the_old_behaviour_when_the_target_is_empty(tmp_path):
    folder, old_model, old_venv = _tiny_model(GetUpEnv, tmp_path, "old")
    new_venv = DummyVecEnv([lambda: GetUpTrackEnv(ref_path=None)])
    model, venv = init_utils.widened_start(folder, new_venv, {
        "policy_kwargs": {"net_arch": {"pi": [8], "vf": [8]}}, "n_steps": 32, "batch_size": 32})
    old_venv.training = venv.training = False       # no statistics updates while comparing
    old_obs = old_venv.reset()
    new_obs = venv.reset()
    n = old_obs.shape[1]
    raw_old = old_venv.get_original_obs()
    raw_new = venv.get_original_obs()
    assert raw_new.shape[1] == n + TARGET_DIMS
    padded = np.concatenate([raw_old, np.zeros((1, TARGET_DIMS))], axis=1)
    assert np.allclose(venv.normalize_obs(padded)[:, :n], old_venv.normalize_obs(raw_old))
    a_old, _ = old_model.predict(old_venv.normalize_obs(raw_old), deterministic=True)
    a_new, _ = model.predict(venv.normalize_obs(padded), deterministic=True)
    assert np.allclose(a_old, a_new, atol=1e-5)
    assert new_obs.shape[1] == n + TARGET_DIMS


def test_train_script_picks_the_track_env_only_with_the_track_flag():
    import argparse
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    flags = dict(kick=False, getup=True, loco=False, walk=False, stage=0, host=False)
    assert train.pick_stage(argparse.Namespace(track=True, **flags))[0] is GetUpTrackEnv
    assert train.pick_stage(argparse.Namespace(track=False, **flags))[0] is GetUpEnv


def test_train_script_picks_the_host_recipe_with_the_host_flag():
    import argparse
    import importlib.util
    from humanoid_football.host_getup_env import HostGetUpEnv
    spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    args = argparse.Namespace(kick=False, getup=True, loco=False, walk=False, stage=0,
                              track=False, host=True)
    assert train.pick_stage(args)[0] is HostGetUpEnv


def test_a_lying_start_joins_the_clip_where_the_human_looks_like_him(ref_file):  # noqa: F811
    env = GetUpTrackEnv(ref_path=ref_file)
    env.reset(seed=0, options={"mode": "back", "assist": 0.0})
    motion, index = env._ref
    height = float(env.data.xpos[env.pelvis][2])
    worst = np.abs(motion["pelvis_pos"][:, 2] - height).max()
    assert abs(motion["pelvis_pos"][index, 2] - height) <= worst * 0.5     # a low frame, not the end
    assert index < 0.6 * len(motion["q"])
