"""固定输入的数值验证。无需 MuJoCo 渲染或环境采样。"""

import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO as ReferencePPO
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.distributions import Normal

if __package__:
    from .policies import PG, PPO, TRPO, clipped_loss, gaussian_kls
else:
    from policies import PG, PPO, TRPO, clipped_loss, gaussian_kls


class _SpacesOnly(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float64)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)


class TestPolicyUpdates(unittest.TestCase):
    def model(self, cls, **kwargs):
        env = DummyVecEnv([_SpacesOnly, _SpacesOnly])
        self.addCleanup(env.close)
        opts = dict(
            n_steps=16, batch_size=8, seed=19, device="cpu", learning_rate=0.01,
            policy_kwargs={"net_arch": dict(pi=[8], vf=[8])},
        )
        opts.update(kwargs)
        model = cls("MlpPolicy", env, **opts)
        model.set_logger(Logger(folder=None, output_formats=[]))
        return model

    @staticmethod
    @torch.no_grad()
    def fill(model):
        """手工构造 [时间, 环境, 特征]，避免训练随机性干扰公式对照。"""
        rng = np.random.default_rng(71)
        b = model.rollout_buffer
        b.reset()
        b.observations[:] = rng.normal(size=b.observations.shape)
        obs = torch.tensor(b.observations.reshape(-1, 4), dtype=torch.float32)
        policy = model.policy
        d = policy.get_distribution(obs).distribution
        noise = torch.tensor(rng.normal(size=d.loc.shape), dtype=torch.float32)
        actions = d.loc + d.scale * noise
        b.actions[:] = actions.numpy().reshape(b.actions.shape)
        b.log_probs[:] = d.log_prob(actions).sum(-1).numpy().reshape(b.log_probs.shape)
        b.values[:] = policy.predict_values(obs).numpy().reshape(b.values.shape)
        b.advantages[:] = (noise[:, 0] + 0.7 * noise[:, 1].square()).numpy().reshape(b.advantages.shape)
        b.returns[:] = b.advantages + b.values
        b.full = True
        return obs, noise

    def test_pg_one_actor_step_matches_gaussian_score(self):
        # 改用 SGD 验证整个更新方向和幅度，避免 Adam 第一轮掩盖梯度大小错误。
        lr = 0.025
        m = self.model(PG, n_epochs=3, learning_rate=lr, normalize_advantage=False,
                       max_grad_norm=1e6, ent_coef=0.0)
        p = m.policy
        p.optimizer = torch.optim.SGD(p.parameters(), lr=lr)
        with torch.no_grad():
            p.log_std.copy_(torch.tensor([0.15, 0.1, -0.3]))
        obs, noise = self.fill(m)
        adv = torch.tensor(m.rollout_buffer.advantages.reshape(-1, 1))
        std = p.log_std.detach().clone()
        bias = p.action_net.bias.detach().clone()
        v0 = p.predict_values(obs).detach().clone()
        expected_bias = bias + lr * (adv * noise / std.exp()).mean(0)
        expected_std = std + lr * (adv * (noise.square() - 1)).mean(0)
        m.train()
        torch.testing.assert_close(p.action_net.bias, expected_bias, rtol=1e-5, atol=2e-7)
        torch.testing.assert_close(p.log_std, expected_std, rtol=1e-5, atol=2e-7)
        self.assertFalse(torch.equal(p.predict_values(obs), v0))
        self.assertGreater(m.last_kl, 0)

    def test_pg_critic_passes_leave_actor_unchanged_with_adam(self):
        once = self.model(PG, n_epochs=1)
        many = self.model(PG, n_epochs=3)
        self.fill(once)
        self.fill(many)
        for model in (once, many):
            np.random.seed(37)
            model.train()
        for key, p in once.policy.named_parameters():
            if "value" not in key:
                torch.testing.assert_close(p, many.policy.get_parameter(key), atol=0, rtol=0)

    def test_clipping_has_correct_sign_and_gradient(self):
        # 正优势仅截断过大的概率比，负优势仅截断过小的概率比。
        ratios = torch.tensor([1.5, 0.5, 1.5, 0.5], dtype=torch.float64)
        logp = ratios.log().requires_grad_()
        a = ratios.new_tensor([1, 1, -1, -1])
        loss, _ = clipped_loss(logp, torch.zeros_like(logp), a, 0.2)
        loss.backward()
        self.assertAlmostEqual(loss.item(), -(1.2 + 0.5 - 1.5 - 0.8) / 4)
        torch.testing.assert_close(logp.grad, ratios.new_tensor([0, -0.5, 1.5, 0]) / 4)

    def test_ppo_multiepoch_matches_official_sb3(self):
        opts = dict(n_epochs=3, ent_coef=0.01, clip_range=0.1, clip_range_vf=0.12)
        ours = self.model(PPO, **opts)
        ref = self.model(ReferencePPO, **opts)
        ref.policy.load_state_dict(ours.policy.state_dict())
        self.fill(ours)
        self.fill(ref)
        for m in (ours, ref):
            np.random.seed(13)  # 保持每个 epoch 的抽样顺序一致
            m.train()
        self.assertGreater(ours.last_clip_fraction, 0)
        self.assertAlmostEqual(ours.last_clip_fraction, ref.logger.name_to_value["train/clip_fraction"])
        for name, param in ref.policy.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(ours.policy.get_parameter(name), param, atol=2e-6, rtol=1e-5)

    def test_kl_directions_and_reductions(self):
        # 二维 N(0,I) 对 N(1,4I)，两个方向的 KL 不相同。
        x = torch.zeros((5, 2), dtype=torch.float64)
        a, b = Normal(x, x + 1), Normal(x + 1, x + 2)
        self.assertEqual(gaussian_kls(a, a), (0, 0))
        joint, per_dim = gaussian_kls(a, b)
        self.assertAlmostEqual(joint, 2 * (np.log(2) + 2 / 8 - 0.5))
        self.assertAlmostEqual(per_dim, -np.log(2) + 5 / 2 - 0.5)

    def test_full_buffer_kl_and_trpo_constraint(self):
        for cls, opts in [(PG, {"n_epochs": 2}), (PPO, {"n_epochs": 2}),
                          (TRPO, {"n_critic_updates": 2, "target_kl": 0.01})]:
            with self.subTest(algorithm=cls.__name__):
                m = self.model(cls, **opts)
                obs, _ = self.fill(m)
                with torch.no_grad():
                    old = m.policy.get_distribution(obs).distribution
                    u0, s0 = old.loc.double().clone(), old.scale.double().clone()
                m.train()
                with torch.no_grad():
                    new = m.policy.get_distribution(obs).distribution
                    u1, s1 = new.loc.double(), new.scale.double()
                analytic = (s1 / s0).log() + (s0.square() + (u0 - u1).square()) / (2 * s1.square()) - 0.5
                self.assertGreater(m.last_kl, 0)
                self.assertAlmostEqual(m.last_kl, analytic.sum(-1).mean().item(), places=9)
                if cls is TRPO:
                    measured = m.logger.name_to_value["train/kl_divergence_loss"]
                    self.assertAlmostEqual(m.last_constraint_kl, measured, delta=2e-6)
                    self.assertLessEqual(m.last_constraint_kl, m.target_kl + 2e-6)

    def test_nonfinite_rollout_rejected(self):
        m = self.model(PPO)
        self.fill(m)
        m.rollout_buffer.advantages[2, 0] = np.nan
        with self.assertRaisesRegex(FloatingPointError, "advantages"):
            m.train()

    def test_gae_respects_episode_boundary_and_bootstrap(self):
        m = self.model(PG, gamma=0.9, gae_lambda=0.8)
        b = m.rollout_buffer
        b.rewards.fill(1.0)
        b.values.fill(2.0)
        b.episode_starts[-1, 0] = 1
        b.compute_returns_and_advantage(torch.tensor([3.0, 3.0]), np.array([False, True]))
        # 最后一步第一环境采样截断并自举，第二环境实际结束。
        np.testing.assert_allclose(b.advantages[-1], [1.7, -1.0], atol=1e-6)
        np.testing.assert_allclose(b.advantages[-2], [-1.0, 0.8 - 0.9 * 0.8], atol=1e-6)
        np.testing.assert_allclose(b.returns, b.values + b.advantages)


if __name__ == "__main__":
    unittest.main()
