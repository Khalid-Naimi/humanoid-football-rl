"""Train the robot with PPO. Example: python scripts/train.py --stage 0 --steps 2000000"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_football.checkpoint import LatestSaver, save_latest
from humanoid_football.env import FootballEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--name", default="run")
    parser.add_argument("--save-every", type=int, default=100_000,
                        help="save a viewable robot every N steps")
    parser.add_argument("--resume", help="folder of an earlier run to continue")
    args = parser.parse_args()

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(FootballEnv, n_envs=args.envs, vec_env_cls=SubprocVecEnv,
                       env_kwargs={"stage": args.stage})
    if args.resume:
        env = VecNormalize.load(Path(args.resume) / "vecnorm.pkl", env)
        model = PPO.load(Path(args.resume) / "model", env=env, device="cpu")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
        model = PPO("MlpPolicy", env, device="cpu", verbose=1,
                    tensorboard_log=None, n_steps=1024, batch_size=1024,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.001)
    model.learn(total_timesteps=args.steps, reset_num_timesteps=not args.resume,
                callback=LatestSaver(out, every_steps=args.save_every))
    save_latest(model, out)
    print("saved to", out)


if __name__ == "__main__":
    main()
