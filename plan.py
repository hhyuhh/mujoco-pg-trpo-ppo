"""Fixed 36 main + 16 one-factor runs. The two reference groups are never duplicated."""
from pathlib import Path
from itertools import product
import json
import os

ENVS = ("Hopper-v5", "HalfCheetah-v5", "Walker2d-v5")
SEEDS = (42, 123, 2026, 3407)
ALGOS = ("pg", "trpo", "ppo")


def write_json(path, data):
    temp = Path(str(path) + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def manifest(steps=1_000_000):
    jobs = []
    for seed in SEEDS:
        for env, algo in product(ENVS, ALGOS):
            jobs.append(dict(id=f"{env}_{algo}_{seed}", algo=algo, env=env,
                             seed=seed, group="main", steps=steps,
                             kl=0.01 if algo == "trpo" else None,
                             clip=0.2 if algo == "ppo" else None))
        for group, algo, values in [("kl", "trpo", (.005, .02)), ("clip", "ppo", (.1, .3))]:
            for x in values:
                jobs.append(dict(id=f"{ENVS[0]}_{algo}_{group}{x:g}_{seed}", env=ENVS[0],
                                 algo=algo, seed=seed, group=group, steps=steps,
                                 kl=x if group == "kl" else None, clip=x if group == "clip" else None))
    assert len(jobs) == len({j["id"] for j in jobs}) == 52
    assert sum(j["group"] == "main" for j in jobs) == 36
    for j in jobs:
        if j["group"] != "main":
            assert any(r["group"] == "main" and
                       all(r[k] == j[k] for k in ("algo", "env", "seed", "steps")) for r in jobs)
    return jobs


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
