"""Train the robot with PPO. Example: python scripts/train.py --stage 0 --steps 2000000"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from humanoid_football.checkpoint import LatestSaver, mark_done
from humanoid_football.env import FootballEnv
from humanoid_football.getup_env import GetUpEnv
from humanoid_football.getup_track_env import GetUpTrackEnv
from humanoid_football.host_getup_env import HostGetUpEnv, HostTrackGetUpEnv
from humanoid_football.multicritic import MultiCriticPPO, new_multicritic_ppo
from humanoid_football.init_utils import new_ppo, soften_stats, widened_start
from humanoid_football.loco_env import LocoEnv
from humanoid_football.kick_env import KickEnv
from humanoid_football.walk_env import WalkEnv


STAND_PPO = {"n_steps": 1024, "batch_size": 1024}
# Walking: a bigger brain (34 joints need more than 64x64) and gentler updates.
# walk4 showed approx_kl 2.7 and clip_fraction 0.8: updates far too violent.
WALK_PPO = {"n_steps": 2048, "batch_size": 4096, "n_epochs": 5,
            "learning_rate": 1e-4, "target_kl": 0.02,
            "policy_kwargs": {"net_arch": {"pi": [256, 256], "vf": [256, 256]}}}
# Kick copying: smaller starting noise (std e^-1 = 0.37 -> about 0.15 rad of correction).
KICK_PPO = {**WALK_PPO, "policy_kwargs": {**WALK_PPO["policy_kwargs"],
                                          "log_std_init": -1.0}}
# Get up from scratch (HoST): wider first moves, slightly faster learning, four critics.
HOST_PPO = {**WALK_PPO, "learning_rate": 2e-4,
            "policy_kwargs": {**WALK_PPO["policy_kwargs"], "log_std_init": -0.5}}


def pick_stage(args):
    """(environment class, its arguments, PPO settings) for the chosen stage flag."""
    if args.kick:
        return KickEnv, {}, KICK_PPO
    if args.getup and args.host:
        return (HostTrackGetUpEnv if args.track else HostGetUpEnv), {}, HOST_PPO
    if args.getup:
        return (GetUpTrackEnv if args.track else GetUpEnv), {}, KICK_PPO
    if args.loco:
        return LocoEnv, {}, WALK_PPO
    if args.walk:
        return WalkEnv, {}, WALK_PPO
    return FootballEnv, {"stage": args.stage}, STAND_PPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--walk", action="store_true",
                        help="train the speed-command walker (ignores --stage)")
    parser.add_argument("--kick", action="store_true",
                        help="learn to copy the reference kick (ignores --stage)")
    parser.add_argument("--getup", action="store_true",
                        help="learn to stand up from the ground (ignores --stage)")
    parser.add_argument("--track", action="store_true",
                        help="with --getup: follow a human get-up clip (the robot sees the target)")
    parser.add_argument("--host", action="store_true",
                        help="with --getup: HoST recipe (no clips, fading pull, four critics)")
    parser.add_argument("--loco", action="store_true",
                        help="walk, run, back-pedal, side-step, pushes (ignores --stage)")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--name", default="run")
    parser.add_argument("--save-every", type=int, default=100_000,
                        help="save a viewable robot every N steps")
    parser.add_argument("--resume", help="folder of an earlier run to continue")
    parser.add_argument("--init", help="start from another run's weights, steps counted from 0")
    args = parser.parse_args()

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)       # a new training leg has begun
    env_cls, env_kwargs, ppo_settings = pick_stage(args)
    env = make_vec_env(env_cls, n_envs=args.envs, vec_env_cls=SubprocVecEnv,
                       env_kwargs=env_kwargs)
    source = args.resume or args.init
    if args.init and not args.resume and args.track and not args.host:   # observation grew: widen the old brain
        model, env = widened_start(args.init, env, ppo_settings)
    elif source:
        env = VecNormalize.load(Path(source) / "vecnorm.pkl", env)
        model = (MultiCriticPPO if args.host else PPO).load(Path(source) / "model", env=env,
                                                              device="cpu")
        if args.init and not args.resume and args.loco:
            soften_stats(env, LocoEnv().new_obs_slots())
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=not args.host)
        model = (new_multicritic_ppo(env, ppo_settings, groups=5 if args.track else 4)
                 if args.host else new_ppo(env, ppo_settings))
    # --resume keeps the old step count; --init and fresh runs count from 0
    model.learn(total_timesteps=args.steps, reset_num_timesteps=not args.resume,
                callback=LatestSaver(out, every_steps=args.save_every))
    mark_done(model, out)
    print("saved to", out)


if __name__ == "__main__":
    main()
