# MuJoCo 连续控制中的策略梯度优化

在相同的环境交互预算下，对比普通策略梯度（PG）、信赖域策略优化（TRPO）和近端策略优化（PPO-Clip）。仓库包含训练与独立评估代码、52 次正式训练的原始记录、结果表和绘图脚本。

[分组结果](results/analysis/summary.csv) · [逐次训练结果](results/analysis/runs.csv) · [学习曲线与 KL 数据](results/analysis/curves.csv) · [训练配置清单](results/manifest.json)

## 主实验结果

下表为训练 100 万步后的独立评估回报，按 4 个训练种子计算均值和样本标准差。粗体表示同一任务中平均回报最高的算法。

| 任务 | PG | TRPO | PPO-Clip |
| --- | ---: | ---: | ---: |
| Hopper-v5 | 1320.81 ± 207.87 | 3145.96 ± 263.45 | **3267.17 ± 150.00** |
| HalfCheetah-v5 | 1299.91 ± 188.77 | **3845.26 ± 1438.32** | 2290.80 ± 1022.13 |
| Walker2d-v5 | 394.63 ± 2.85 | **4385.82 ± 1108.93** | 3444.27 ± 1792.44 |

TRPO 在三个任务上的归一化 AUC 均最高。以 Hopper 为例，PPO 的最终回报更高，但 TRPO 在训练前期较快达到 3000 分，归一化 AUC 为 3088.20 分，高于 PPO 的 2722.83 分。

## 用已有日志复现结果

在 Linux 或 WSL 中执行以下命令。只汇总和绘图时，无需训练模型或安装 MuJoCo。

```bash
git clone https://github.com/hhyuhh/mujoco-pg-trpo-ppo.git
cd mujoco-pg-trpo-ppo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.2
python analyze.py --root results --tables-only
python plots/draw.py --root results
```

汇总结果保存在 `results/analysis/`。完整运行产生 52 条训练记录和 15 组统计结果，每组 4 个种子，`missing.csv` 只有表头。绘图程序自动提取 1,040 个逐种子评估点，写入 `results/analysis/per_seed.csv`，图片输出至 `results/figures/PNG/`。

绘图时优先使用系统中文字体。缺少中文字体时自动切换英文标签。需要矢量图时执行 `python plots/draw.py --formats svg pdf`，需要单独指定输出目录时加 `--out figures`。

## 从头训练与评估

在上面创建的虚拟环境中安装完整依赖。系统为 Linux，实验使用 Python 3.12.3、PyTorch 2.5.1、Gymnasium 1.2.2、MuJoCo 3.3.7、Stable-Baselines3 与 SB3-Contrib 2.7.1。数据由策略和环境在线交互生成，无需外部数据集。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v test_policies
```

### 单次训练

以下命令用 Hopper 上的 PPO 和种子 42 演示训练、评估与重载。训练期间每 5 万步自动独立评估，结束时将模型和观测归一化统计量保存到 `one/runs/Hopper-v5_ppo_42/`。最后一条命令重载本次训练产物并核对最终评估回报。

```bash
mkdir -p one
python plan.py > one/manifest.json
python train.py --root one --id Hopper-v5_ppo_42 --device cpu
python train.py --root one --id Hopper-v5_ppo_42 --device cpu --reevaluate
```

单次训练使用新的运行目录，其他实验 ID 见 [manifest.json](results/manifest.json)。仓库保留正式实验日志，权重与归一化文件由本地训练生成。

### 全部 52 次训练

批处理程序使用 Linux 文件锁。将新实验写入 `reproduction/`，与仓库中的 `results/` 分开。中断后重复执行同一命令，可跳过已完成的训练。

```bash
python -u batch.py --root reproduction --workers 13 --device cpu --steps 1000000
python plots/draw.py --root reproduction
```

正式实验的服务器配有 16 核 CPU、120 GiB 内存和 RTX 4090。训练在 CPU 上运行，每进程使用 1 个 PyTorch 线程，最多并行 13 个进程。单次主实验训练平均用时约 4–8 分钟，独立评估另计。同配置完成整批训练、评估与汇总约 29 分钟。资源较少时可降低 `--workers`，总用时将随之变化。

## 实验设计

- 三个任务分别运行 PG、TRPO、PPO-Clip。训练种子为 42、123、2026、3407，共 36 次主实验。每次训练 500 轮，每轮从 8 个环境各采集 250 步，共 100 万步。
- Hopper 单因素实验分别考察 TRPO 的 KL 阈值（0.005、0.010、0.020）和 PPO 的截断系数（0.10、0.20、0.30）。其中 0.010 与 0.20 对应主实验设置，其余四组各运行 4 个种子，新增 16 次训练。
- 策略与价值网络各有两个 64 单元的 Tanh 隐藏层。训练采用对角高斯策略和在线观测、奖励归一化。折扣因子为 0.99，GAE 参数为 0.95，Adam 学习率为 0.0003，小批大小为 125。TRPO 只用 Adam 更新价值网络。
- 独立评估冻结观测归一化统计量，使用均值动作，累计原始奖励。前 19 次评估各运行 5 回合，初始种子为 1000000–1000004。末次使用 10 个留出回合，初始种子为 2000000–2000009。独立评估不计入训练交互预算和训练时间。
- 归一化 AUC 为第 5 万至 100 万步的评估回报曲线按梯形法积分后除以 95 万步。后期波动为单次训练最后 5 个评估回报的样本标准差。
- 跨算法比较使用联合 KL（旧策略到新策略，动作维度求和后对样本取平均）。TRPO 的阈值检查使用约束 KL（新策略到旧策略，对样本和动作维度取平均）。两者均基于裁剪动作前的分布。PPO 的截断系数不规定 KL 上界。

## 代码与数据

| 位置 | 内容 |
| --- | --- |
| [plan.py](plan.py) | 任务、算法、训练种子与单因素实验清单 |
| [train.py](train.py) | `params` 配置参数，`run` 建立环境并训练，`Evaluation.run` 独立评估，`Diagnostics.record` 逐轮记录指标 |
| [policies.py](policies.py) | `pg_loss` 与 `PG._update` 实现整批 PG，`clipped_loss` 与 `PPO._update` 实现多轮截断更新，`TRPO._update` 调用信赖域求解器，`gaussian_kls` 计算两种 KL |
| [batch.py](batch.py) | 并行调度、跳过已完成任务、重启未完成任务和汇总结果 |
| [test_policies.py](test_policies.py) | 8 项数值测试，覆盖梯度、截断分支、策略更新、KL 和 GAE |
| [analyze.py](analyze.py) | 检查训练完整性，按种子计算指标，汇总均值与标准差 |
| [plots/draw.py](plots/draw.py) | 读取正式记录，绘制主对比、学习曲线、更新幅度、稳定性与超参数敏感性图表 |
| [results/runs/](results/runs/) | 每次训练的 `config.json`、逐轮 `progress.csv`、逐回合 `evaluations.jsonl` 和完成记录 `done.json` |
| [results/identity.json](results/identity.json) | 正式训练所用核心脚本的 SHA-256 与设备类型 |

公开的配置文件省略主机名和系统构建信息。训练日志和逐回合评估值来自正式实验。可从 [Hopper 上 PPO 种子 42 的原始评估记录](results/runs/Hopper-v5_ppo_42/evaluations.jsonl) 追溯单次回报。
