"""One process per independent seed. No rendering; CPU simulations and selectable Torch device."""
import os
for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import csv
import json
import time
from pathlib import Path
import platform
import socket
import sys
import traceback

import gymnasium as gym
import mujoco
import numpy as np
import torch
import stable_baselines3
import sb3_contrib
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from policies import PG, PPO, TRPO
from plan import write_json

CLASSES = {"pg": PG, "ppo": PPO, "trpo": TRPO}
NENV = 8
HORIZON = 250
ROLLOUT = NENV * HORIZON
INTERVAL = 50_000
N_FINAL = 10
N_PERIODIC = 5
FIELDS = ["steps", "updates", "elapsed_s", "sample_s", "update_s", "kl", "constraint_kl",
          "line_search_ok", "clip_fraction", "train_return", "train_length", "eval_return",
          "eval_std", "eval_episodes", "eval_s", "policy_std", "gpu_memory_mib"]


def params(job):
    cfg = dict(learning_rate=3e-4, n_steps=HORIZON, batch_size=125, gamma=.99,
               gae_lambda=.95, normalize_advantage=True, seed=job["seed"],
               policy_kwargs={"net_arch": dict(pi=[64, 64], vf=[64, 64])})
    if job["algo"] == "trpo":
        cfg.update(target_kl=job["kl"], n_critic_updates=10, cg_max_steps=15,
                   sub_sampling_factor=1, cg_damping=.1, line_search_max_iter=10,
                   line_search_shrinking_factor=.8)
    else:
        cfg.update(ent_coef=0., vf_coef=.5, n_epochs=10, max_grad_norm=.5)
        if job["algo"] == "ppo":
            cfg["clip_range"] = job["clip"]
    return cfg


def info(device):
    return dict(host=socket.gethostname(), python=sys.version, platform=platform.platform(),
                torch=torch.__version__, mujoco=mujoco.__version__, gymnasium=gym.__version__,
                sb3=stable_baselines3.__version__, sb3_contrib=sb3_contrib.__version__,
                numpy=np.__version__, device=device, threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name() if device == "cuda" else None)


class Evaluation:
    """Independent episodes, fixed initial conditions. The training normalizer is read-only here."""
    def __init__(self, env_id):
        self.envs = [gym.make(env_id) for _ in range(N_FINAL)]

    def close(self):
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def run(self, model, stats, final):
        # Deliberately hold out ten distinct seeds for the last policy.
        n = N_FINAL if final else N_PERIODIC
        start = 2_000_000 if final else 1_000_000
        obs = np.stack([e.reset(seed=start+i)[0] for i, e in enumerate(self.envs[:n])])
        alive = np.ones(n, dtype=bool)
        scores = np.zeros(n)
        lengths = np.zeros(n, dtype=int)
        while alive.any():
            idx = np.flatnonzero(alive)
            actions, _ = model.predict(stats.normalize_obs(obs[idx]), deterministic=True)
            for k, a in zip(idx, actions):
                o, reward, terminated, truncated, _ = self.envs[k].step(a)
                obs[k] = o
                scores[k] += reward
                lengths[k] += 1
                alive[k] = not (terminated or truncated)
        if not np.isfinite(scores).all():
            raise FloatingPointError("non-finite evaluation")
        return [{"seed": start+i, "return": float(scores[i]), "length": int(lengths[i])}
                for i in range(n)]


class Diagnostics(BaseCallback):
    """SB3 invokes on_rollout_start after the previous update; record the last at training_end."""
    def __init__(self, job, folder, evaluator, log, episodes):
        super().__init__()
        self.job, self.folder, self.evaluator = job, folder, evaluator
        self.table = csv.DictWriter(log, fieldnames=FIELDS)
        self.table.writeheader()
        self.log, self.episodes = log, episodes
        self.seconds = 0.
        self.last = None
        self.count = 0

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps:
            self.record(False)
        self.tick = time.perf_counter()

    def _on_training_end(self):
        self.record(True)

    def record(self, final):
        duration = time.perf_counter() - self.tick
        self.seconds += duration
        m = self.model
        steps = int(m.num_timesteps)
        self.count += 1
        if steps != self.count * ROLLOUT or steps > self.job["steps"]:
            raise RuntimeError("interaction budget mismatch")
        eps = list(m.ep_info_buffer)
        row = dict(steps=steps, updates=self.count, elapsed_s=self.seconds,
                   sample_s=max(0, duration - m.last_update_s), update_s=m.last_update_s,
                   kl=m.last_kl, policy_std=m.policy.log_std.detach().exp().mean().item(),
                   gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20 if m.device.type=="cuda" else 0.)
        if isinstance(m, TRPO):
            row.update(constraint_kl=m.last_constraint_kl,
                       line_search_ok=m.logger.name_to_value.get("train/is_line_search_success"))
        if isinstance(m, PPO):
            row.update(clip_fraction=m.last_clip_fraction)
        if eps:
            row.update(train_return=float(np.mean([e["r"] for e in eps])),
                       train_length=float(np.mean([e["l"] for e in eps])))
        if final or steps % INTERVAL == 0:
            t = time.perf_counter()
            data = self.evaluator.run(m, self.training_env, final)
            vals = [e["return"] for e in data]
            self.episodes.write(json.dumps(dict(steps=steps, final=final, episodes=data)) + "\n")
            self.episodes.flush()
            row.update(eval_return=float(np.mean(vals)), eval_std=float(np.std(vals, ddof=1)),
                       eval_episodes=len(data), eval_s=time.perf_counter()-t)
            print(f"{self.job['id']} {steps}/{self.job['steps']} return={np.mean(vals):.2f} "
                  f"kl={m.last_kl:.6f} train_steps/s={steps/self.seconds:.1f}", flush=True)
        self.table.writerow(row)
        self.log.flush()
        self.last = row
        if final or self.count == 1 or self.count % 10 == 0:
            write_json(self.folder/"latest.json", row)


def run(job, folder, device):
    if job["steps"] < ROLLOUT or job["steps"] % ROLLOUT:
        raise ValueError(f"Budget must be divisible by {ROLLOUT}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = params(job)
    config = dict(job=job, params=cfg, platform=info(device), n_envs=NENV, eval_interval=INTERVAL,
                  evaluation="deterministic; periodic 1000000..1000004; final 2000000..2000009",
                  normalize_obs=True, normalize_reward=True, norm_clip=10., activation="Tanh",
                  distribution="diagonal Gaussian; actions clipped by SB3 before env.step")
    write_json(folder/"config.json", config)
    vec = make_vec_env(job["env"], n_envs=NENV, seed=job["seed"])
    env = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=10., gamma=cfg["gamma"])
    ev = Evaluation(job["env"])
    try:
        model = CLASSES[job["algo"]]("MlpPolicy", env, device=device, **cfg)
        if model.device.type != device:
            raise RuntimeError(f"Unexpected fallback to {model.device}")
        started = time.perf_counter()
        with (folder/"progress.csv").open("x", newline="") as log, (folder/"evaluations.jsonl").open("x") as episodes:
            cb = Diagnostics(job, folder, ev, log, episodes)
            model.learn(job["steps"], callback=cb, log_interval=None)
            if cb.last["steps"] != job["steps"] or cb.last["eval_episodes"] != N_FINAL:
                raise RuntimeError("missing final evaluation")
        model.save(folder/"policy.zip")
        env.save(str(folder/"normalize.pkl"))
        write_json(folder/"done.json", dict(id=job["id"], wall_s=time.perf_counter()-started, **cb.last))
    finally:
        ev.close()
        env.close()


def reevaluate(folder, device):
    # Only load files generated by this project on the trusted experiment machine.
    cfg = json.loads((folder/"config.json").read_text())
    job = cfg["job"]
    model = CLASSES[job["algo"]].load(folder/"policy.zip", device=device)
    env = VecNormalize.load(str(folder/"normalize.pkl"), make_vec_env(job["env"], n_envs=1))
    env.training = False
    ev = Evaluation(job["env"])
    try:
        data = ev.run(model, env, True)
        logged = json.loads((folder/"evaluations.jsonl").read_text().splitlines()[-1])["episodes"]
        np.testing.assert_allclose([r["return"] for r in data], [r["return"] for r in logged],
                                   atol=1e-5, rtol=1e-5)
        print("Reloaded model reproduces final evaluation:", job["id"])
    finally:
        ev.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--id", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--reevaluate", action="store_true")
    args = p.parse_args()
    job = next(j for j in json.loads((args.root/"manifest.json").read_text()) if j["id"] == args.id)
    folder = args.root/"runs"/args.id
    if args.reevaluate:
        reevaluate(folder, args.device)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            run(job, folder, args.device)
        except BaseException:
            (folder/"exception.txt").write_text(traceback.format_exc())
            raise
