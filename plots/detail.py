"""单任务曲线、指标对比图和Hopper两类波动的对照。"""
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt

def draw_details(results, fonts, save_figure):
    _, serif, cn, song = fonts
    families = [serif, song] if song else [serif]
    A, E = (results.methods, results.envs)
    C = ['#4564a6', '#00776d', '#c24c1a']
    S = ['#4e69a2', '#00776d', '#a23e6a']
    L = ['--', '-', '-.']
    M = ['o', 's', '^']

    def get(group, env, key, metric):
        # 多图使用百万步，单任务图的横轴使用万步。
        x, y, sd = results.curve(group, env, key, metric)
        return (x * 100, y, sd)

    def main_metric(metric, suffix='_mean'):
        return np.array([[float(results.stats['main', env,
            key][metric + suffix]) for key in A] for env in E])
    names = {'learn0': '图12_Hopper回报', 'learn1': '图14_HalfCheetah回报', 'learn2': '图16_Walker2d回报',
        'learn3': '图21_TRPO回报', 'learn4': '图23_PPO回报', 'kl0': '图13_Hopper联合KL',
        'kl1': '图15_HalfCheetah联合KL', 'kl2': '图17_Walker2d联合KL', 'kl3': '图22_TRPO约束KL',
        'kl4': '图24_PPO联合KL', 'briefcurve0': '图09a_Hopper学习曲线', 'briefcurve1': '图09b_HalfCheetah学习曲线',
        'briefcurve2': '图09c_Walker2d学习曲线', 'klmain': '图11_平均联合KL', 'brieffinal': '图03_最终回报柱状图',
        'auc_per_step': '图06_归一化AUC', 'elapsed_s': '图07_单次训练用时', 'late_eval_sd': '图19_后期波动'}

    def save(fig, key):
        save_figure(fig, names[key], 390)
    mpl.rcParams.update({'font.family': families, 'font.size': 14, 'xtick.labelsize': 14,
        'ytick.labelsize': 14, 'axes.labelsize': 14, 'legend.fontsize': 14, 'axes.linewidth': 0.7,
        'axes.edgecolor': '#536676', 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.unicode_minus': False, 'xtick.color': '#253948', 'ytick.color': '#253948',
        'text.color': '#1c3546', 'axes.labelcolor': '#253948', 'xtick.major.size': 3,
        'ytick.major.size': 0, 'axes.axisbelow': True, 'lines.solid_capstyle': 'round',
        'savefig.facecolor': 'white'})
    w = 17.2 / 2.54

    def chart(ht=3.25):
        f = plt.figure(figsize=(w, ht))
        ax = f.add_axes([0.127, 0.205, 0.842, 0.636])
        ax.grid(axis='y', color='#d9e1e6', linewidth=0.65)
        return (f, ax)

    def legend(f):
        kw = dict(loc='upper center', bbox_to_anchor=(0.53, 1.018), ncol=3, frameon=False,
            columnspacing=1.1, handlelength=1.8, handletextpad=0.42)
        f.legend(**kw)
    mpl.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'path'})

    # 使用相同的任务与配色绘制回报和更新幅度。
    cases = [('main', e, A, A) for e in E] + [('kl', E[0], results.sweeps['kl'],
        ['0.005', '0.010', '0.020']), ('clip', E[0], results.sweeps['clip'], ['0.10', '0.20', '0.30'])]
    for j, (g, e, ks, labs) in enumerate(cases):
        pal = C if j < 3 else [S[0], C[1 if j == 3 else 2], S[2]]
        for m in ('eval_return', 'constraint_kl' if g == 'kl' else 'kl'):
            f, ax = chart(3.1 if m == 'eval_return' else 2.95)
            for i, k in enumerate(ks):
                x, y, s = get(g, e, k, m)
                col = pal[i]
                if m == 'eval_return':
                    ax.fill_between(x, y - s, y + s, facecolor=col, alpha=0.115, edgecolor='none')
                else:
                    ax.scatter(x, y, s=5, c=col, alpha=0.23, linewidths=0, zorder=2)
                    x = x.reshape(-1, 10).mean(axis=1)
                    y = y.reshape(-1, 10).mean(axis=1)
                    if g == 'kl':
                        ax.axhline(float(k), lw=1, alpha=0.75, ls=':', color=col)
                ax.plot(x, y, color=col, ls=L[i], marker=M[i], mfc='white', mec=col, mew=1.15, markersize=5,
                    markevery=[0, 4, 9, 14, 19] if len(x) == 20 else [2, 12, 22, 32, 42], label=labs[i],
                    lw=1.85)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_xlim(0, 101.5)
            ax.set_xlabel('训练交互步数（万步）' if cn else 'Training steps (×10⁴)', labelpad=3)
            if m == 'eval_return':
                ax.set_ylim(-550, 6100 if j in (1, 2) else 4650)
                ax.set_yticks([0, 1500, 3000, 4500, 6000] if j in (1, 2) else [0, 1000, 2000, 3000, 4000])
            elif g == 'kl':
                ax.set_ylim(0, 0.022)
                ax.set_yticks([0, 0.005, 0.01, 0.015, 0.02])
            elif g == 'clip':
                ax.set_ylim(0, 0.104)
                ax.set_yticks([0, 0.025, 0.05, 0.075, 0.1])
            else:
                ax.set_yscale('log')
                ax.set_ylim(1e-06, 1.25)
                ax.set_yticks([1e-06, 0.0001, 0.01, 1], ['1E-6', '1E-4', '0.01', '1'])
                ax.minorticks_off()
            legend(f)
            save(f, ('learn' if m == 'eval_return' else 'kl') + str(j))

    # 每个任务内并列三种算法，误差线为训练种子间的样本标准差。
    for m, yl, yt in [('auc_per_step', 4400, [0, 1000, 2000, 3000, 4000]),
        ('elapsed_s', 545, [0, 125, 250, 375, 500]), ('late_eval_sd', 1210, [0, 300, 600, 900, 1200])]:
        f, ax = chart(3.04)
        ax.set_position([0.103, 0.14, 0.88, 0.706])
        v = main_metric(m)
        s = main_metric(m, '_sd')
        for i, k in enumerate(A):
            x = np.arange(3) + (i - 1) * 0.248
            ax.bar(x, v[:, i], width=0.214, label=k, color=C[i], alpha=0.92)
            ax.errorbar(x, v[:, i], yerr=s[:, i], fmt='none', ecolor='#172e45', linewidth=1.15, capsize=3)
        ax.set_ylim(-105 if m == 'late_eval_sd' else 0, yl)
        ax.set_yticks(yt)
        ax.set_xticks(np.arange(3), E)
        ax.set_xlim(-0.47, 2.47)
        legend(f)
        save(f, m)
    f, ax = chart(3.1)
    ax.set_position([0.137, 0.14, 0.84, 0.69])
    ax.set_yscale('log')
    v = main_metric('kl_mean')
    s = main_metric('kl_mean', '_sd')
    for i, k in enumerate(A):
        x = np.arange(3) + (i - 1) * 0.18
        ax.errorbar(x, v[:, i], yerr=s[:, i], marker=M[i], markersize=9, capsize=5, lw=1.7, color=C[i],
            ls='none', label=k)
    ax.set_yticks([1e-05, 0.0001, 0.001, 0.01, 0.1], ['0.00001', '0.0001', '0.001', '0.01', '0.1'])
    ax.set_xticks(np.arange(3), E)
    ax.minorticks_off()
    ax.set_xlim(-0.44, 2.44)
    ax.set_ylim(8e-06, 0.125)
    legend(f)
    save(f, 'klmain')
    for j, e in enumerate(E):
        f = plt.figure(figsize=(w, 2.43))
        a = f.add_axes([0.137, 0.235, 0.829, 0.572])
        a.grid(axis='y', color='#d4dfe6', linewidth=0.65)
        for i, k in enumerate(A):
            x, y, s = get('main', e, k, 'eval_return')
            a.fill_between(x, y - s, y + s, fc=C[i], ec='none', alpha=0.135)
            a.plot(x, y, c=C[i], marker=M[i], lw=1.8, ms=5, markevery=[0, 4, 9, 14, 19], ls=L[i],
                mfc='white', mec=C[i], mew=1.2, label=k)
        a.set_ylim(-520, 4600 if not j else 6200)
        a.set_yticks([0, 1000, 2000, 3000, 4000] if not j else [0, 1500, 3000, 4500, 6000])
        a.set_xlim(0, 101.6)
        a.set_xticks([0, 20, 40, 60, 80, 100])
        a.set_xlabel('训练交互步数（万步）' if cn else 'Training steps (×10⁴)', labelpad=1.7)
        a.set_ylabel('评估回报' if cn else 'Return', labelpad=5)
        f.text(0.015, 0.915, '(' + chr(97 + j) + ')   ' + e, weight='bold', ha='left', va='center',
            fontsize=14)
        f.legend(ncol=3, loc='center right', bbox_to_anchor=(0.99, 0.915), frameon=False, columnspacing=1,
            handlelength=1.7, handletextpad=0.37)
        save(f, 'briefcurve' + str(j))
    f = plt.figure(figsize=(w, 3.48))
    ax = f.add_axes([0.14, 0.129, 0.844, 0.717])
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d3dee5', linewidth=0.6)
    y, s = (main_metric('final_return'), main_metric('final_return', '_sd'))
    for i, k in enumerate(A):
        x = np.arange(3) + (i - 1) * 0.257
        ax.bar(x, y[:, i], width=0.222, label=k, color=C[i], alpha=0.935)
        ax.errorbar(x, y[:, i], yerr=s[:, i], linewidth=1.15, capsize=3.2, fmt='none', ecolor='#253746')
        for q, xx in enumerate(x):
            ax.annotate(f'{y[q, i]:.0f}', xy=(xx, y[q, i] + s[q, i]), xytext=(0, 4.6),
                textcoords='offset points', ha='center', va='bottom', size=14, color='#1d2f44')
    ax.set_xticks(np.arange(3), E)
    ax.set_yticks([0, 1500, 3000, 4500, 6000])
    ax.set_ylabel('最终回报（分）' if cn else 'Final return')
    ax.set_xlim(-0.49, 2.49)
    ax.set_ylim(0, 6500)
    legend(f)
    save(f, 'brieffinal')

    # 图02复现Word图表的九个均值，图03另绘制每组的样本标准差。
    fig, ax = chart(3.0)
    ax.set_position([0.12, 0.16, 0.85, 0.65])
    values = main_metric('final_return')
    for i, label in enumerate(A):
        ax.bar(np.arange(3) + (i - 1) * 0.23, values[:, i], 0.2, label=label, color=C[i])
    ax.set_xticks(np.arange(3), E)
    ax.set_ylim(0, max(5000, 1.1 * values.max()))
    legend(fig)
    save_figure(fig, '图02_最终平均回报', 390)
    mpl.rcParams.update({'font.family': families, 'font.size': 14, 'axes.linewidth': 0.68,
        'axes.edgecolor': '#526677', 'axes.spines.right': False, 'axes.spines.top': False,
        'xtick.color': '#193043', 'ytick.color': '#193043', 'text.color': '#193043',
        'axes.labelcolor': '#193043', 'xtick.major.size': 3, 'ytick.major.size': 0, 'axes.axisbelow': True,
        'savefig.facecolor': 'white', 'svg.fonttype': 'path', 'pdf.fonttype': 42})

    # 图20区分不同种子的最终回报差异和单次训练后的回报波动。
    fig = plt.figure(figsize=(17.2 / 2.54, 3.42))
    for i, (g, ks, title, xl) in enumerate([('kl', ['0.005', '0.010', '0.020'], '(a)   TRPO',
        'KL 阈值 δ' if cn else 'KL limit δ'),
        ('clip', ['0.10', '0.20', '0.30'], '(b)   PPO', '截断系数 ε' if cn else 'Clip range ε')]):
        ax = fig.add_axes([0.146 + i * 0.442, 0.219, 0.395, 0.52])
        x = np.arange(3)
        s = [results.stats[g, E[0], key] for key in results.sweeps[g]]
        data = []
        for r in s:
            members = [results.runs[k] for k in r['ids'].split(';')]
            v = [np.std([float(k['final_return']) for k in members], ddof=1),
                np.mean([float(k['late_eval_sd']) for k in members])]
            np.testing.assert_allclose(v, [float(r['final_return_sd']), float(r['late_eval_sd_mean'])])
            data.append(v)
        ax.grid(axis='y', c='#d7e1e7', lw=0.7)
        for j, (label, col) in enumerate([('最终回报的跨种子标准差' if cn else 'Final SD across seeds', '#31577c'),
            ('平均后期波动' if cn else 'Mean late SD', '#bb551e')]):
            y = np.array(data)[:, j]
            b = ax.bar(x + (j - 0.5) * 0.385, y, 0.335, color=col, label=label if i == 0 else None)
            ax.bar_label(b, fmt='%.0f', padding=1, fontsize=12.8, color=col)
        ax.set_title(title, pad=7, fontsize=14, fontweight='bold')
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks(x, ks)
        ax.set_xlabel(xl, labelpad=3.5)
        ax.set_ylim(0, 1250)
        ax.set_yticks([0, 300, 600, 900, 1200])
        if not i:
            ax.set_ylabel('标准差（分）' if cn else 'SD')
        else:
            ax.tick_params(labelleft=False)
    fig.legend(loc='upper center', ncol=2, bbox_to_anchor=(0.52, 1.028), handletextpad=0.48,
        columnspacing=1.1, handlelength=1.3, frameon=False)
    save_figure(fig, '图20_跨种子差异与后期波动', 450)
