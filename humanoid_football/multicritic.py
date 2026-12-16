"""Multi-critic PPO, as HoST (arXiv 2502.08378) uses for standing up.

A single critic gets one number per step, so a big reward (standing) drowns the
small ones (smooth motion, feet under the body) and HoST reports 0% success with
one critic. Here the environment reports one reward per group in
`info["group_rewards"]`; the brain has one value estimate per group, each group
gets its own advantage, every advantage is scaled to the same size, and they are
added with the group weights. Saved models load as a normal PPO for acting.
"""
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.utils import explained_variance, obs_as_tensor
from torch import nn

GROUPS = ("task", "style", "smooth", "after", "mimic")   # HoST's four reward groups, + copy-the-human
N_GROUPS = 4                                              # default: HoST's four (mimic is optional)
GROUP_WEIGHTS = np.array([2.5, 1.0, 0.1, 1.0, 1.5])      # HoST: task 2.5, style 1, regularisation 0.1, post-task 1


def group_gae(rewards, values, starts, last_values, last_dones, gamma, lam):
    """GAE for every group. Shapes: rewards/values (steps, envs, groups), starts (steps, envs)."""
    steps = len(rewards)
    adv = np.zeros_like(rewards)
    carry = np.zeros_like(rewards[0])
    for t in reversed(range(steps)):
        if t == steps - 1:
            alive, ahead = 1.0 - np.asarray(last_dones, dtype=float), last_values
        else:
            alive, ahead = 1.0 - starts[t + 1], values[t + 1]
        alive = alive[:, None]
        delta = rewards[t] + gamma * ahead * alive - values[t]
        carry = delta + gamma * lam * alive * carry
        adv[t] = carry
    return adv, adv + values


def combine_advantages(adv, weights):
    """(steps, envs, groups) -> (steps, envs): each group scaled to unit spread, then weighted sum."""
    flat = adv.reshape(-1, adv.shape[-1])
    scaled = (adv - flat.mean(axis=0)) / (flat.std(axis=0) + 1e-8)
    return (scaled * weights).sum(axis=-1)


class ReturnScaler:
    """Divides each group's reward by the spread of its discounted return (like VecNormalize does)."""

    def __init__(self, groups, gamma):
        self.stats, self.gamma, self._ret = RunningMeanStd(shape=(groups,)), gamma, 0.0

    def __call__(self, rewards, dones):
        self._ret = self._ret * self.gamma + rewards
        self.stats.update(self._ret)
        self._ret = np.where(np.asarray(dones)[:, None], 0.0, self._ret)
        return rewards / np.sqrt(self.stats.var + 1e-8)


class MultiCriticPolicy(ActorCriticPolicy):
    """Acts like the usual policy; the value head has one output per reward group."""

    def __init__(self, *args, n_groups=N_GROUPS, **kwargs):
        self.n_groups = n_groups
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "n_groups": self.n_groups}

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, self.n_groups)
        nn.init.orthogonal_(self.value_net.weight, gain=1.0)
        nn.init.zeros_(self.value_net.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)


class MultiCriticPPO(PPO):
    """PPO with one critic per reward group (the environment gives info['group_rewards'])."""

    def __init__(self, policy, env, **kwargs):
        self._scaler, self._batch = None, None
        super().__init__(MultiCriticPolicy if policy == "MlpPolicy" else policy, env, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        if self._scaler is None:           # a loaded model brings its own (with its statistics)
            self._scaler = ReturnScaler(self.policy.n_groups, self.gamma)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["_batch"]       # the last rollout is not worth saving

    def _bootstrap_truncated(self, rewards, dones, infos):
        """A try cut off by the time limit is not a failure: add the value it would have had."""
        for idx, done in enumerate(dones):
            if done and infos[idx].get("terminal_observation") is not None \
                    and infos[idx].get("TimeLimit.truncated", False):
                last = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                with th.no_grad():
                    rewards[idx] += self.gamma * self.policy.predict_values(last)[0].cpu().numpy()

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        self.policy.set_training_mode(False)
        count, low, high = env.num_envs, self.action_space.low, self.action_space.high
        store = {key: [] for key in ("obs", "act", "rew", "val", "logp", "start")}
        callback.on_rollout_start()
        for _ in range(n_rollout_steps):
            with th.no_grad():
                actions, values, log_probs = self.policy(obs_as_tensor(self._last_obs, self.device))
            actions = actions.cpu().numpy()
            new_obs, _, dones, infos = env.step(np.clip(actions, low, high))
            self.num_timesteps += count
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            rewards = self._scaler(np.stack([i["group_rewards"] for i in infos]), dones)
            self._bootstrap_truncated(rewards, dones, infos)
            for key, item in zip(store, (self._last_obs, actions, rewards, values.cpu().numpy(),
                                         log_probs.cpu().numpy(), self._last_episode_starts)):
                store[key].append(np.array(item, dtype=np.float32))
            self._last_obs, self._last_episode_starts = new_obs, dones
        with th.no_grad():
            last_values = self.policy.predict_values(obs_as_tensor(new_obs, self.device)).cpu().numpy()
        data = {key: np.stack(items) for key, items in store.items()}
        adv, ret = group_gae(data["rew"], data["val"], data["start"], last_values, dones,
                             self.gamma, self.gae_lambda)
        data.update(adv=adv, ret=ret, mixed=combine_advantages(adv, GROUP_WEIGHTS[:adv.shape[-1]]))
        self._batch = {k: v.reshape(-1, *v.shape[2:]) for k, v in data.items()}
        callback.on_rollout_end()
        return True

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        data = {k: th.as_tensor(v, device=self.device) for k, v in self._batch.items()}
        size, stats, stop = len(data["logp"]), {"pg": [], "vf": [], "ent": [], "kl": [], "clip": []}, False
        for _ in range(self.n_epochs):
            order = th.randperm(size)
            for start in range(0, size - self.batch_size + 1, self.batch_size):
                pick = order[start:start + self.batch_size]
                kl = self._update(data, pick, clip, stats)
                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
            self._n_updates += 1
            if stop:
                break
        self._log_training(stats, data)

    def _update(self, data, pick, clip, stats):
        values, log_prob, entropy = self.policy.evaluate_actions(data["obs"][pick], data["act"][pick])
        adv = data["mixed"][pick]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = th.exp(log_prob - data["logp"][pick])
        policy_loss = -th.min(adv * ratio, adv * th.clamp(ratio, 1 - clip, 1 + clip)).mean()
        value_loss = ((data["ret"][pick] - values) ** 2).mean(dim=0).sum()
        entropy_loss = -th.mean(entropy) if entropy is not None else th.mean(log_prob)
        loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
        self.policy.optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.policy.optimizer.step()
        with th.no_grad():
            log_ratio = log_prob - data["logp"][pick]
            kl = float(th.mean((th.exp(log_ratio) - 1) - log_ratio))
        stats["pg"].append(policy_loss.item())
        stats["vf"].append(value_loss.item())
        stats["ent"].append(entropy_loss.item())
        stats["kl"].append(kl)
        stats["clip"].append(float(th.mean((th.abs(ratio - 1) > clip).float())))
        return kl

    def _log_training(self, stats, data):
        record = self.logger.record
        record("train/entropy_loss", np.mean(stats["ent"]))
        record("train/policy_gradient_loss", np.mean(stats["pg"]))
        record("train/value_loss", np.mean(stats["vf"]))
        record("train/approx_kl", np.mean(stats["kl"]))
        record("train/clip_fraction", np.mean(stats["clip"]))
        record("train/explained_variance", explained_variance(
            data["val"].flatten().cpu().numpy(), data["ret"].flatten().cpu().numpy()))
        record("train/std", th.exp(self.policy.log_std).mean().item())
        record("train/n_updates", self._n_updates, exclude="tensorboard")


def new_multicritic_ppo(venv, settings, gamma=0.995, groups=N_GROUPS):
    """A fresh multi-critic brain (HoST uses a long horizon: gamma 0.995)."""
    kwargs = {**settings.get("policy_kwargs", {}), "n_groups": groups}
    settings = {**settings, "policy_kwargs": kwargs}
    return MultiCriticPPO("MlpPolicy", venv, device="cpu", verbose=1, tensorboard_log=None,
                          gamma=gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=0.001, **settings)
