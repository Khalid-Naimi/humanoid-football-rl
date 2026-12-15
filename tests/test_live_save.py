"""Training saves the newest robot regularly so the viewer can reload it."""
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from humanoid_football.checkpoint import LatestSaver, snapshot_time
from humanoid_football.env import FootballEnv


def test_saves_model_and_stats_during_training(tmp_path):
    env = VecNormalize(make_vec_env(FootballEnv, n_envs=1,
                                    env_kwargs={"stage": 0}))
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu")
    model.learn(256, callback=LatestSaver(tmp_path, every_steps=128))
    assert (tmp_path / "model.zip").exists()
    assert (tmp_path / "vecnorm.pkl").exists()
    assert not list(tmp_path.glob("tmp_*"))      # no half-written files left


def test_snapshot_time_is_none_when_nothing_saved(tmp_path):
    assert snapshot_time(tmp_path) is None


def test_progress_file_and_ten_million_style_snapshots(tmp_path):
    import json
    env = VecNormalize(make_vec_env(FootballEnv, n_envs=1,
                                    env_kwargs={"stage": 0}))
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu")
    model.learn(256, callback=LatestSaver(tmp_path, every_steps=128,
                                          snapshot_every=256))
    saved = json.loads((tmp_path / "progress.json").read_text())
    assert saved["num_timesteps"] >= 128
    assert list(tmp_path.glob("ckpt_*/model.zip"))


def test_finishing_writes_the_done_marker_with_final_steps(tmp_path):
    import json
    from humanoid_football.checkpoint import mark_done
    env = VecNormalize(make_vec_env(FootballEnv, n_envs=1,
                                    env_kwargs={"stage": 0}))
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, device="cpu")
    model.learn(64)
    mark_done(model, tmp_path)
    assert json.loads((tmp_path / "progress.json").read_text())["num_timesteps"] == 64
    assert (tmp_path / "DONE").exists()
