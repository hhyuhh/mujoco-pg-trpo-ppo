"""面向连续控制的策略更新，使用 SB3 2.7.1 的网络、采样和 GAE。

PG 的整批目标与 PPO-Clip 的多轮更新在本文件实现。PPO 对照论文
https://arxiv.org/abs/1707.06347 及 SB3 的归一化、调度与优化器约定：
https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/ppo/ppo.py
TRPO 直接调用 sb3-contrib 2.7.1 的共轭梯度与回溯线搜索：
https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v2.7.1/sb3_contrib/trpo/trpo.py
所有 KL 统计使用环境裁剪动作前的对角高斯策略，覆盖本轮全部采样状态。
"""

import math
import time

import numpy as np
import torch
from sb3_contrib import TRPO as ContribTRPO
from stable_baselines3 import PPO as SB3PPO
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as F


def _advantage(batch, normalize):
    a = batch.advantages.detach()
    if normalize and a.numel() > 1:
        return (a - a.mean()) / (a.std() + 1e-8)
    return a


def pg_loss(log_prob, advantage):
    """最小化负的似然比梯度目标，优势估计不参与求导。"""
    return -(log_prob * advantage.detach()).mean()


def clipped_loss(log_prob, old_log_prob, advantage, epsilon):
    """PPO-Clip 的负代理目标，并返回未截断概率比供诊断。"""
    ratio = (log_prob - old_log_prob.detach()).exp()
    weighted = advantage.detach()
    bounded = ratio.clamp(1.0 - epsilon, 1.0 + epsilon)
    return -torch.minimum(ratio * weighted, bounded * weighted).mean(), ratio


@torch.no_grad()
def _snapshot(policy, observations):
    # SB3 在下一次 get_distribution 时会重用包装对象，须独立保留参数。
    d = policy.get_distribution(observations).distribution
    if not isinstance(d, Normal):
        raise TypeError("Expected a diagonal Gaussian policy")
    return Normal(d.loc.detach().double().clone(), d.scale.detach().double().clone())


def gaussian_kls(old, new):
    """分别返回联合 KL(old||new) 状态均值、SB3 TRPO 的逐维反向 KL 均值。"""
    joint = kl_divergence(old, new).sum(dim=-1).mean().item()
    constraint = kl_divergence(new, old).mean().item()
    if not all(math.isfinite(v) and v >= -1e-12 for v in (joint, constraint)):
        raise FloatingPointError(f"Invalid Gaussian KL: {joint}, {constraint}")
    return max(0.0, joint), max(0.0, constraint)


class _MeasuredUpdate:
    """在完整的一轮更新两侧测量 KL，不改变采样顺序及小批量随机数流。"""

    def train(self):
        started = time.perf_counter()
        if self.use_sde or self.policy.squash_output:
            raise ValueError("Only unsquashed MlpPolicy with use_sde=False is supported")
        buf = self.rollout_buffer
        if not buf.full:
            raise ValueError("Incomplete rollout")
        for name in ("observations", "actions", "advantages", "returns", "log_probs", "values"):
            if not np.isfinite(getattr(buf, name)).all():
                raise FloatingPointError(f"Non-finite rollout field: {name}")
        # get() 会把 [时间, 环境, 特征] 改为 [样本, 特征]，故仅在此前取一次状态。
        obs = torch.tensor(
            buf.observations.reshape(-1, *self.observation_space.shape),
            dtype=torch.float32, device=self.device,
        )
        old = _snapshot(self.policy, obs)
        self._update()
        with torch.no_grad():
            if not torch.isfinite(torch.nn.utils.parameters_to_vector(self.policy.parameters())).all():
                raise FloatingPointError("Non-finite policy or value parameters")
        self.last_kl, self.last_constraint_kl = gaussian_kls(old, _snapshot(self.policy, obs))
        self.logger.record("train/actual_kl", self.last_kl)
        self.logger.record("train/constraint_kl", self.last_constraint_kl)
        self.last_update_s = time.perf_counter() - started


class _FirstOrder(_MeasuredUpdate, SB3PPO):
    def _start(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        if self.n_epochs < 1:
            raise ValueError("n_epochs must be positive")

    def _step(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        opt = self.policy.optimizer
        # grad=None 使 Adam 完全跳过未参与本次目标的参数及其动量。
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.max_grad_norm, error_if_nonfinite=True
        )
        opt.step()


class PG(_FirstOrder):
    """每个 rollout 只更新一次策略。n_epochs 仅控制基线拟合轮数。"""

    def _update(self):
        self._start()
        if any(p.requires_grad for p in self.policy.features_extractor.parameters()):
            raise ValueError("PG requires separate actor/critic parameters (use standard MlpPolicy)")
        batch = next(self.rollout_buffer.get())
        dist = self.policy.get_distribution(batch.observations)
        log_prob = dist.log_prob(batch.actions)
        actor = pg_loss(log_prob, _advantage(batch, self.normalize_advantage))
        entropy = dist.entropy().mean()
        self._step(actor - self.ent_coef * entropy)

        # 单独拟合 V(s) 到 GAE 的 lambda-return。predict_values 不遍历策略分支。
        losses = []
        for _ in range(self.n_epochs):
            for part in self.rollout_buffer.get(self.batch_size):
                prediction = self.policy.predict_values(part.observations).flatten()
                critic = F.mse_loss(prediction, part.returns)
                self._step(self.vf_coef * critic)
                losses.append(critic.detach())
        self._n_updates += 1
        self.logger.record("train/n_updates", self._n_updates)
        self.logger.record("train/policy_gradient_loss", actor.item())
        self.logger.record("train/entropy_loss", -entropy.item())
        self.logger.record("train/value_loss", torch.stack(losses).mean().item())


class PPO(_FirstOrder):
    """对同批轨迹进行多轮随机小批量更新，采样策略的 log_prob 保持固定。"""

    def _update(self):
        self._start()
        progress = self._current_progress_remaining
        eps = self.clip_range(progress)
        vf_limit = self.clip_range_vf(progress) if self.clip_range_vf is not None else None
        metrics = []
        stop = False
        for _ in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                value, logp, entropy = self.policy.evaluate_actions(b.observations, b.actions)
                actor, ratio = clipped_loss(
                    logp, b.old_log_prob, _advantage(b, self.normalize_advantage), eps
                )
                baseline = value.flatten()
                if vf_limit is not None:
                    delta = (baseline - b.old_values).clamp(-vf_limit, vf_limit)
                    baseline = b.old_values + delta
                critic = F.mse_loss(baseline, b.returns)
                entropy_loss = -entropy.mean()
                loss = actor + self.ent_coef * entropy_loss + self.vf_coef * critic
                with torch.no_grad():
                    fraction = ((ratio - 1).abs() > eps).float().mean()
                    # 仅用于可选提前停止，正式比较使用整轮更新前后的解析 KL。
                    approx = ((ratio - 1) - (logp - b.old_log_prob)).mean()
                    metrics.append(torch.stack((actor, critic, entropy_loss, fraction, approx)))
                    if self.target_kl is not None and approx > 1.5 * self.target_kl:
                        stop = True
                        break
                self._step(loss)
            self._n_updates += 1
            if stop:
                break
        stats = torch.stack(metrics).mean(dim=0)
        if not torch.isfinite(stats).all():
            raise FloatingPointError("Non-finite PPO update metrics")
        names = ("policy_gradient_loss", "value_loss", "entropy_loss", "clip_fraction", "approx_kl")
        for name, val in zip(names, stats.tolist()):
            self.logger.record("train/" + name, val)
        self.last_clip_fraction = stats[3].item()
        self.logger.record("train/clip_range", eps)
        self.logger.record("train/n_updates", self._n_updates)


class TRPO(_MeasuredUpdate, ContribTRPO):
    """不改变原库训练过程，仅附加同一口径的更新前后诊断。"""

    def _update(self):
        ContribTRPO.train(self)
