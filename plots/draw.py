"""从正式训练记录重绘第1至26图和两张图像表。运行 python plots/draw.py。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt

if __package__:
    from .panels import draw_panels
    from .detail import draw_details
else:
    from panels import draw_panels
    from detail import draw_details


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(observed, expected, label):
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-12, err_msg=label)


class Results:
    """核对正式实验的52个独立训练、15组比较和全部评估点。"""

    envs = ("Hopper-v5", "HalfCheetah-v5", "Walker2d-v5")
    methods = ("PG", "TRPO", "PPO")
    sweeps = {"kl": ("0.005", "0.01", "0.02"), "clip": ("0.1", "0.2", "0.3")}

    def __init__(self, root):
        analysis = root / "analysis"
        if read_csv(analysis / "missing.csv"):
            raise ValueError("存在未完成的训练，请先检查missing.csv并重新汇总。")
        rows = read_csv(analysis / "runs.csv")
        self.runs = {r["id"]: r for r in rows}
        summary = read_csv(analysis / "summary.csv")
        self.stats = {(r["group"], r["env"], r["setting"]): r for r in summary}
        if len(rows) != 52 or len(self.runs) != 52 or len(summary) != 15 or len(self.stats) != 15:
            raise ValueError("绘图需要完整的52次训练和15组比较。请先运行analyze.py。")

        self.seeds = {}
        for rid, run in self.runs.items():
            progress = read_csv(root / "runs" / rid / "progress.csv")
            if [int(r["steps"]) for r in progress] != list(range(2000, 1_000_001, 2000)):
                raise ValueError(f"{rid}的训练步数与正式配置不一致。")
            values = {int(r["steps"]): float(r["eval_return"]) for r in progress if r["eval_return"]}
            if list(values) != list(range(50_000, 1_000_001, 50_000)):
                raise ValueError(f"{rid}的评估点不完整。")
            y = np.asarray(list(values.values()))
            self.seeds[rid] = y
            if not np.isfinite(y).all():
                raise ValueError(f"{rid}存在非有限评估回报。")
            # 20个等间距评估点覆盖19个相邻区间，用梯形法核对归一化AUC。
            check([y[-1], y[-5:].std(ddof=1), ((y[1:] + y[:-1]) / 2).mean()],
                  [float(run[m]) for m in ("final_return", "late_eval_sd", "auc_per_step")], rid)

        series = defaultdict(list)
        for r in read_csv(analysis / "curves.csv"):
            if int(r["n"]) != 4:
                raise ValueError("每个曲线点都应包含4个种子。")
            key = (r["group"], r["env"], r["setting"], r["metric"])
            series[key].append((int(r["steps"]) / 1e6, float(r["mean"]), float(r["sd"])))
        self.lines = {k: np.asarray(sorted(v)).T for k, v in series.items()}

        for (group, env, key), row in self.stats.items():
            # 配对线必须连接同一种子，不能依赖CSV中的行顺序。
            ids = sorted(row["ids"].split(";"), key=lambda rid: int(self.runs[rid]["seed"]))
            if [int(self.runs[rid]["seed"]) for rid in ids] != [42, 123, 2026, 3407]:
                raise ValueError(f"种子不匹配 {row['ids']}")
            row["ids"] = ";".join(ids)
            returns = np.stack([self.seeds[rid] for rid in ids])
            x, mean, sd = self.curve(group, env, key, "eval_return")
            check(x, np.arange(1, 21) / 20, "evaluation steps")
            check(mean, returns.mean(axis=0), "evaluation mean")
            check(sd, returns.std(axis=0, ddof=1), "evaluation SD")
            kl = "constraint_kl" if group == "kl" else "kl"
            x, means, _ = self.curve(group, env, key, kl)
            check(x, np.arange(1, 501) / 500, "KL steps")
            check(means.mean(), self.samples(group, env, key, kl + "_mean").mean(), kl)

    def curve(self, group, env, key, metric):
        return self.lines[group, env, key, metric]

    def samples(self, group, env, key, metric):
        row = self.stats[group, env, key]
        values = np.asarray([float(self.runs[rid][metric]) for rid in row["ids"].split(";")])
        check([values.mean(), values.std(ddof=1)],
              [float(row[metric + suffix]) for suffix in ("_mean", "_sd")], metric)
        return values

    def export_seeds(self, path):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("id", "step", "eval_return"))
            for rid, y in self.seeds.items():
                writer.writerows((rid, step * 50_000, value) for step, value in enumerate(y, 1))


def fonts(language):
    available = {f.name for f in font_manager.fontManager.ttflist}

    def pick(*names):
        return next((n for n in names if n in available), None)

    cn = pick("Microsoft YaHei", "PingFang SC", "SimHei", "Noto Sans CJK SC",
              "Source Han Sans CN", "Source Han Sans SC", "WenQuanYi Zen Hei",
              "SimSun", "Noto Sans CJK JP", "Arial Unicode MS")
    if language == "zh" and not cn:
        raise SystemExit("未找到中文字体。可安装Noto Sans CJK SC，或用--lang en绘制英文标签。")
    if language == "en":
        cn = None
    if not cn and language == "auto":
        print("CJK fonts unavailable. Using English labels.")
    sans = pick("Arial", "Liberation Sans", "DejaVu Sans")
    serif = pick("Times New Roman", "Liberation Serif", "DejaVu Serif")
    return sans, serif, cn, (pick("SimSun", "Songti SC") or cn) if cn else None


def expand_limits(fig):
    """在其他机器上重跑时，训练耗时等数值可能超出原图刻度。"""
    groups = defaultdict(list)
    for ax in fig.axes:
        if ax.axison and ax.has_data():
            groups[ax.get_yscale(), *ax.get_ylim()].append(ax)
    for (scale, lo, hi), axes in groups.items():
        low = min(ax.dataLim.ymin for ax in axes)
        high = max(ax.dataLim.ymax for ax in axes)
        if lo <= low and high <= hi:
            continue
        for ax in axes:
            if scale == "log":
                ax.set_ylim(min(lo, low / 2) if low > 0 else lo, max(hi, high * 2))
                ax.yaxis.set_major_locator(mpl.ticker.LogLocator())
                ax.yaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
            else:
                pad = (high - low) * .15
                ax.set_ylim(min(lo, low - pad if low < lo else lo), max(hi, high + pad))
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
                ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"), help="含analysis和runs的结果目录")
    parser.add_argument("--out", type=Path, help="同时指定图表和per_seed.csv的输出目录")
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png"])
    parser.add_argument("--lang", choices=["auto", "zh", "en"], default="auto")
    parser.add_argument("--dpi", type=int, help="统一PNG分辨率，默认按图型使用390至600dpi")
    args = parser.parse_args()
    if args.dpi is not None and args.dpi <= 0:
        parser.error("--dpi must be positive")
    output = args.out or args.root / "figures"
    data = Results(args.root)
    selected_fonts = fonts(args.lang)
    for fmt in args.formats:
        (output / fmt.upper()).mkdir(parents=True, exist_ok=True)
    data.export_seeds((args.out or args.root / "analysis") / "per_seed.csv")
    written = set()

    def save(fig, stem, dpi=600):
        if stem in written:
            raise ValueError(f"Duplicate figure name {stem}")
        expand_limits(fig)
        for fmt in args.formats:
            fig.savefig(output / fmt.upper() / f"{stem}.{fmt}", dpi=args.dpi or dpi)
        written.add(stem)
        plt.close(fig)

    with mpl.rc_context():
        draw_panels(data, selected_fonts, save)
    with mpl.rc_context():
        draw_details(data, selected_fonts, save)
    print(f"Rendered {len(written)} figures and tables in {output}")


if __name__ == "__main__":
    main()
