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
