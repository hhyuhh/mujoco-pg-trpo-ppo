"""Aggregate completed runs only. Usage: python analyze.py --root results

Each training seed contributes ONE final evaluation mean. All between-seed
uncertainties use sample SD (ddof=1), left blank for a single seed. Sensitivity
comparisons reuse the main Hopper runs. No synthetic points before the first
evaluation are inserted. The learning-curve AUC is divided by its step span.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ENVS = ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5"]
ALGOS = ["pg", "trpo", "ppo"]
COLORS = ["#2863A7", "#B6531B", "#087E70"]
INDEX = ["group", "env", "algo", "setting"]
METRICS = [
    "final_return", "final_episode_sd", "auc_per_step", "late_eval_sd",
    "elapsed_s", "steps_per_s", "total_update_s", "kl_mean", "kl_sd", "kl_max",
    "constraint_kl_mean", "constraint_kl_max", "constraint_exceed_fraction",
]


def read_runs(root, plan):
    """Report absent, incomplete, and invalid logs separately from scored runs."""
    runs, missing = {}, []
    for job in plan:
        rid = job["id"]
        folder = root / "runs" / rid
        csv = folder / "progress.csv"
        status = {"id": rid, "env": job["env"], "algo": job["algo"],
                  "seed": job["seed"], "target_steps": job["steps"], "last_steps": None}
        done = (folder / "done.json").is_file()
        try:
            if not done and not csv.is_file():
                missing.append(dict(status, reason="no progress log"))
                continue
            df = pd.read_csv(csv)
            for name in ["steps", "elapsed_s", "update_s", "kl", "eval_return", "eval_std"]:
                df[name] = pd.to_numeric(df[name], errors="raise")
            if df.empty:
                raise ValueError("empty log")
            status["last_steps"] = df.steps.iloc[-1]
            if not done:
                missing.append(dict(status, reason="no completion marker"))
                continue
            if job["algo"] == "trpo":
                df["constraint_kl"] = pd.to_numeric(df["constraint_kl"], errors="raise")
            df = df.set_index("steps")
            if (not df.index.is_unique or not df.index.is_monotonic_increasing
                    or not np.isfinite(df.index).all() or df.index[-1] < job["steps"]):
                raise ValueError("invalid step order or budget not reached")
            updates = df.loc[df.index > 0]
            cols = ["elapsed_s", "update_s", "kl"]
            if job["algo"] == "trpo":
                cols.append("constraint_kl")
            if not np.isfinite(updates[cols]).all().all() or df.elapsed_s.iloc[-1] <= 0:
                raise ValueError("missing update statistics or invalid time")
            ev = df[["eval_return", "eval_std"]].dropna(how="all")
            if (ev.empty or ev.index[-1] != df.index[-1]
                    or not np.isfinite(ev).all().all()):
                raise ValueError("missing final evaluation or invalid evaluation statistics")
            runs[rid] = df
        except (OSError, KeyError, ValueError, pd.errors.ParserError) as exc:
            missing.append(dict(status, reason=f"invalid log: {exc}"))
    columns = ["id", "env", "algo", "seed", "target_steps", "last_steps", "reason"]
    return runs, pd.DataFrame(missing, columns=columns)


def run_stats(job, df, start, stop):
    ev = df.eval_return.dropna()
    area = np.nan
    if stop > start:
        # Interpolate endpoints only within each seed's measured interval.
        x = np.r_[start, ev.index[(ev.index > start) & (ev.index < stop)], stop]
        y = np.interp(x, ev.index, ev)
        area = np.dot(np.diff(x), (y[1:] + y[:-1]) / 2) / (stop - start)
    updates = df.loc[df.index > 0]
    result = {
        **job, "actual_steps": df.index[-1], "eval_count": len(ev),
        "final_return": ev.iloc[-1], "final_episode_sd": df.eval_std.iloc[-1],
        "auc_start": start, "auc_stop": stop, "auc_per_step": area,
        "late_eval_sd": ev[ev.index >= df.index[-1] * 0.8].std(),
        "elapsed_s": df.elapsed_s.iloc[-1],
        "steps_per_s": df.index[-1] / df.elapsed_s.iloc[-1],
        "total_update_s": updates.update_s.sum(),
        "kl_mean": updates.kl.mean(), "kl_sd": updates.kl.std(),
        "kl_max": updates.kl.max(),
        "constraint_kl_mean": np.nan, "constraint_kl_max": np.nan,
        "constraint_exceed_fraction": np.nan,
    }
    if job["algo"] == "trpo":
        # Use the exact statistic checked in TRPO's line search, not the
        # joint forward KL used in the cross-method plots.
        c = updates.constraint_kl
        result.update(constraint_kl_mean=c.mean(), constraint_kl_max=c.max(),
                      constraint_exceed_fraction=(c > job["kl"]).mean())
    return result


def memberships(job):
    env, algo = job["env"], job["algo"]
    if job["group"] == "main":
        yield "main", env, algo, algo.upper()
    if env == "Hopper-v5" and algo in ("trpo", "ppo"):
        param = "kl" if algo == "trpo" else "clip"
        if job["group"] in ("main", param):
            yield param, env, algo, f"{job[param]:g}"


def aggregate(plan, runs, out):
    spans, groups = {}, {}
    for job in plan:
        for key in memberships(job):
            groups.setdefault(key, []).append(job["id"])
        if job["id"] in runs:
            e = runs[job["id"]].eval_return.dropna()
            spans.setdefault(job["env"], []).append((e.index[0], e.index[-1]))
    bounds = {env: (max(x[0] for x in s), min(x[1] for x in s))
              for env, s in spans.items()}
    stats = {j["id"]: run_stats(j, runs[j["id"]], *bounds[j["env"]])
             for j in plan if j["id"] in runs}
    per_run = pd.DataFrame(stats.values()) if stats else pd.DataFrame(columns=["id"] + METRICS)
    per_run.to_csv(out / "runs.csv", index=False)
    summaries, traces = [], []
    for key, expected in groups.items():
        tags = dict(zip(INDEX, key))
        ids = [rid for rid in expected if rid in stats]
        summary = dict(tags, n=len(ids), planned=len(expected), ids=";".join(ids))
        summaries.append(summary)
        values = per_run.loc[per_run.id.isin(ids), METRICS].astype(float)
        for column in METRICS:
            summary[column + "_mean"] = values[column].mean()
            summary[column + "_sd"] = values[column].std()
        if not ids:
            continue
        metrics = ["eval_return", "constraint_kl" if key[0] == "kl" else "kl"]
        for metric in metrics:
            # Match exact step counts only. Keep each point's coverage visible.
            cols = [runs[r][metric].dropna() for r in ids]
            data = pd.concat(cols, axis=1, keys=ids).sort_index()
            if metric != "eval_return":
                data = data.loc[data.index > 0]
            traces.append(pd.DataFrame(dict(
                **tags, metric=metric, steps=data.index, n=data.count(axis=1),
                mean=data.mean(axis=1), sd=data.std(axis=1),
            )).reset_index(drop=True))
    summary = pd.DataFrame(summaries)
    curves = pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(
        columns=INDEX + ["metric", "steps", "n", "mean", "sd"])
    summary.to_csv(out / "summary.csv", index=False)
    curves.to_csv(out / "curves.csv", index=False)
    return summary, curves


def plot(summary, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import EngFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#152E46",
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#ACBCCA",
        "axes.titleweight": "bold", "axes.titlepad": 10, "grid.color": "#E1E7ED",
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    })

    def panel(ax, rows, metric, title, unit):
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y")
        if rows.empty or rows.n.sum() == 0:
            ax.text(0.5, 0.5, "Awaiting completed runs", ha="center",
                    transform=ax.transAxes, color="#64748B")
            ax.set_xticks([])
            ax.set_yticks([])
            return
        is_curve = metric in {"eval_return", "kl", "constraint_kl"}
        labels = []
        for i, row in enumerate(rows.itertuples(index=False)):
            color = COLORS[i % len(COLORS)]
            name = row.setting + f" ({row.n}/{row.planned})"
            labels.append(name)
            if row.n == 0:
                continue
            if is_curve:
                selected = ((curves.group == row.group) & (curves.env == row.env)
                            & (curves.setting == row.setting) & (curves.metric == metric)
                            & (curves.n == row.n))
                series = curves.loc[selected]
                x, y, sd = (series[k].to_numpy(dtype=float) for k in ["steps", "mean", "sd"])
                ax.plot(x, y, color=color, lw=1.45, label=name, marker="o" if len(x) == 1 else None)
                if np.isfinite(sd).any():
                    ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.12, lw=0)
                if metric == "constraint_kl":
                    ax.axhline(float(row.setting), color=color, ls="--", lw=1.0)
            else:
                value, sd = getattr(row, metric + "_mean"), getattr(row, metric + "_sd")
                if np.isfinite(value):
                    ax.bar(i, value, width=0.57, color=color,
                           yerr=sd if np.isfinite(sd) else None, capsize=4)
        if is_curve:
            ax.set_xlabel("Environment steps")
            ax.xaxis.set_major_formatter(EngFormatter(places=None, sep=""))
            ax.locator_params(axis="x", nbins=5)
            ax.legend(loc="best")
        else:
            ax.axhline(0, color="#ACBCCA", lw=0.7)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels([s.replace(" (", "\n(") for s in labels], fontsize=9)

    def save(fig, name, title):
        fig.suptitle(title + "    |    Mean ± 1 SD across seeds", fontsize=13,
                     fontweight="bold")
        fig.savefig(out / (name + ".png"), dpi=190, bbox_inches="tight")
        plt.close(fig)

    for name, metric, title, unit in [
        ("learning", "eval_return", "Learning curves", "Evaluation return"),
        ("policy_kl", "kl", "Policy change per update", "KL(old || new)"),
        ("final", "final_return", "Final policy performance", "Evaluation return"),
        ("runtime", "elapsed_s", "Training time", "Seconds"),
        ("efficiency", "auc_per_step", "Sample efficiency", "Evaluation AUC / step span"),
        ("stability", "late_eval_sd", "Variability in the last 20% of training", "Within-run return SD"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.25), constrained_layout=True)
        for ax, env in zip(axes, ENVS):
            rows = summary[(summary.group == "main") & (summary.env == env)]
            rows = rows.sort_values("algo", key=lambda s: s.map(ALGOS.index))
            panel(ax, rows, metric, env, unit)
        save(fig, name, title)

    for group, title, metric, unit in [
        ("kl", "TRPO / KL limits", "constraint_kl", "Line-search KL (dashed limits)"),
        ("clip", "PPO / clip ranges", "kl", "KL(old || new)"),
    ]:
        rows = summary[summary.group == group].sort_values("setting", key=pd.to_numeric)
        if not rows.empty:
            fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.25), constrained_layout=True)
            panel(axes[0], rows, "eval_return", "Learning curves", "Evaluation return")
            panel(axes[1], rows, metric, "Policy updates", unit)
            panel(axes[2], rows, "final_return", "Final performance", "Evaluation return")
            save(fig, "sensitivity_" + group, "Hopper-v5    |    " + title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.root / "manifest.json").read_text(encoding="utf-8-sig"))
    if not plan or len({j["id"] for j in plan}) != len(plan):
        raise ValueError("Expected a nonempty manifest with unique run IDs")
    out = args.root / "analysis"
    out.mkdir(exist_ok=True)
    runs, missing = read_runs(args.root, plan)
    missing.to_csv(out / "missing.csv", index=False)
    summary, curves = aggregate(plan, runs, out)
    if not args.tables_only:
        plot(summary, curves, out)
    print(f"Completed and valid: {len(runs)}/{len(plan)}. Tables and figures: {out}")
    if not missing.empty:
        print(f"Partial results. See {out / 'missing.csv'} before interpreting comparisons.")


if __name__ == "__main__":
    main()
