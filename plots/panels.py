"""三联图、配对种子比较和主结果表。"""
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt, colors as mc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

def draw_panels(data, fonts, save):
    SAN, SER, CN, _ = fonts
    ZH = bool(CN)
    ALG, ENV = (data.methods, data.envs)
    curve, samples = (data.curve, data.samples)
    stat, perseed = (data.stats, data.seeds)
    ink = '#172231'
    muted = '#404E61'
    grid = '#D7DEE5'
    C = ['#425FAD', '#007B67', '#CC5116']
    S = ['#53729C', '#007B67', '#A74672']
    M = ['o', 's', '^']
    LS = [(0, (3.8, 1.7)), '-', (0, (4, 1.35, 1.3, 1.35))]
    mpl.rcParams.update({'font.family': [SAN, CN] if CN else [SAN], 'mathtext.fontset': 'stix',
        'font.size': 8.4, 'axes.labelsize': 8.6, 'axes.titlesize': 9.2, 'text.color': ink,
        'axes.labelcolor': ink, 'axes.linewidth': 0.62, 'axes.edgecolor': '#526174',
        'axes.spines.right': False, 'axes.spines.top': False, 'axes.axisbelow': True, 'xtick.color': muted,
        'ytick.color': muted, 'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'xtick.major.width': 0.55, 'ytick.major.width': 0.55,
        'xtick.major.pad': 3, 'ytick.major.pad': 3, 'legend.frameon': False,
        'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'round', 'axes.unicode_minus': True,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'path', 'svg.hashsalt': 'pg2026',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white'})

    def mix(c, white=0.5):
        return (1 - white) * np.array(mc.to_rgb(c)) + white

    def lang(en, zh):
        return zh if ZH else en

    def stroke(i, palette=C):
        return dict(color=palette[i], linestyle=LS[i], lw=1.45, marker=M[i], ms=3.6, mec=palette[i],
            mew=0.9, mfc='white')

    def handles(pal=C):
        return [Line2D([], [], **stroke(i, pal)) for i in range(3)]

    def legend(fig, hs, labels, center=0.516):
        fig.legend(hs, labels, ncol=len(labels), loc='center', bbox_to_anchor=(center, 0.943),
            handlelength=2.6, handletextpad=0.6, columnspacing=2.25, fontsize=8.5)

    def panels(titles=ENV, uneven=False, category=False):
        fig = plt.figure(figsize=(7.22, 2.58))
        axes = []
        for i, title in enumerate(titles):
            a = fig.add_axes([0.082 + i * 0.327, 0.149 if category else 0.209, 0.251,
                0.623 if category else 0.563]) if uneven else fig.add_axes([0.085 + i * 0.309,
                0.149 if category else 0.209, 0.278, 0.623 if category else 0.563])
            axes.append(a)
            a.grid(axis='y', lw=0.45, color=grid)
            a.set_title('(' + chr(97 + i) + ')  ' + title, fontsize=9.25, fontweight='bold', pad=5)
            a.tick_params(axis='x', length=0 if category else 2.3)
        return (fig, axes)

    def xsteps(a):
        a.set_xlim(-0.008, 1.018)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '0.25', '0.50', '0.75', '1.00'])
        a.set_xlabel(lang('Environment steps (×10⁶)', '环境交互步数（百万）'), labelpad=3)

    def yscale(a, lims, ticks, label='', hide=False):
        a.set_ylim(*lims)
        a.set_yticks(ticks)
        if not hide and max(ticks) >= 1000:
            a.set_yticklabels([f'{t:,.0f}' for t in ticks])
        if hide:
            a.tick_params(labelleft=False)
        if label:
            a.set_ylabel(label, labelpad=4)

    def learning(a, g, e, keys, pal):
        for i, k in enumerate(keys):
            x, y, s = curve(g, e, k, 'eval_return')
            a.fill_between(x, y - s, y + s, fc=pal[i], ec='none', alpha=0.141)
            a.plot(x, y, **stroke(i, pal), markevery=[0, 4, 9, 14, 19])
        xsteps(a)

    def overview():
        fig, ax = panels()
        legend(fig, handles(), ALG)
        for i, e in enumerate(ENV):
            a = ax[i]
            learning(a, 'main', e, ALG, C)
            yscale(a, (-500, 6000), [0, 1500, 3000, 4500, 6000],
                lang('Evaluation return', '评估回报') if not i else '', i > 0)
        save(fig, '图01_学习曲线总览')

    def dotlegend(fig):
        legend(fig, [Line2D([], [], marker='o', ls='none', mfc='white', ms=4, mec=muted, mew=0.8),
            Line2D([], [], marker='D', ms=4.3, color=ink, lw=1.1)],
            [lang('Individual seed', '单个随机种子'), lang('Mean ± 1 SD', '均值 ± 1 个标准差')])

    def swarm(a, x, values, col, offset=0, lbl=True):
        y = values.mean()
        sd = values.std(ddof=1)
        a.scatter(x + np.array([-0.242, -0.142, 0.142, 0.242]), values, facecolors='white', edgecolors=col,
            alpha=0.96, s=13, lw=0.81, zorder=4)
        a.errorbar(x, y, yerr=sd, fmt='D', color=col, mew=0.92, ms=4.7, capsize=3.4, elinewidth=1.15,
            zorder=5)
        if lbl:
            a.annotate(f'{y:,.0f}', (x, max(values.max(), y + sd)), xytext=(0, 5 + offset),
                textcoords='offset points', ha='center', va='bottom', fontsize=7.8, fontweight='bold',
                color=col)

    def final():
        fig, ax = panels(category=True)
        dotlegend(fig)
        for j, e in enumerate(ENV):
            a = ax[j]
            for i, k in enumerate(ALG):
                swarm(a, i, samples('main', e, k, 'final_return'), C[i])
            a.set_xlim(-0.53, 2.53)
            a.set_xticks([0, 1, 2], ALG)
            yscale(a, (0, 6700), [0, 1500, 3000, 4500, 6000], lang('Final return', '最终回报') if not j else '',
                j > 0)
        save(fig, '图04_最终回报与各训练种子')

    def klline(a, x, y, i, pal):
        # 500个点记录每轮的跨种子均值，折线按连续10轮取均值。
        a.scatter(x, y, s=1.32, alpha=0.2, c=pal[i], edgecolors='none', zorder=2)
        a.plot(x.reshape(-1, 10).mean(axis=1), y.reshape(-1, 10).mean(axis=1), **stroke(i, pal),
            markevery=[4, 14, 24, 34, 44], zorder=3)

    def klfig():
        fig, ax = panels()
        legend(fig, handles(), ALG)
        for j, e in enumerate(ENV):
            a = ax[j]
            a.set_yscale('log')
            a.set_ylim(1e-06, 1.65)
            a.set_yticks([1e-06, 0.0001, 0.01, 1])
            a.yaxis.set_minor_locator(NullLocator())
            if j:
                a.tick_params(labelleft=False)
            else:
                a.set_ylabel(lang('Joint KL (old ‖ new)', '联合 KL（旧 ‖ 新）'))
            for i, k in enumerate(ALG):
                x, y, _ = curve('main', e, k, 'kl')
                if not (y > 0).all():
                    raise ValueError('Logarithmic KL plot requires positive means.')
                klline(a, x, y, i, C)
            xsteps(a)
            if j == 1:
                p = np.argmax(y)
                a.plot(x[p], y[p], 'o', ms=3, mfc='white', mec=C[2], mew=0.8)
                a.annotate(f'{y[p]:.3f}', (x[p], y[p]), xytext=(0.54, 0.47), ha='center', va='center',
                    color=C[2], fontsize=7.6, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', lw=0.65, color=C[2]))
        save(fig, '图10_联合KL变化')

    def efficiency():
        fig, ax = panels(category=True)
        legend(fig, [Patch(facecolor=mix(c, 0.14), edgecolor=c) for c in C], ALG)
        for j, e in enumerate(ENV):
            a = ax[j]
            for i, k in enumerate(ALG):
                v = samples('main', e, k, 'auc_per_step')
                a.bar(i, v.mean(), width=0.6, color=mix(C[i], 0.14), edgecolor=C[i], lw=0.68, zorder=2)
                a.errorbar(i, v.mean(), yerr=v.std(ddof=1), fmt='none', color=ink, capsize=3.4,
                    elinewidth=0.95, zorder=3)
                a.annotate(f'{v.mean():,.0f}', (i, v.mean() + v.std(ddof=1)), xytext=(0, 4.5),
                    textcoords='offset points', ha='center', color=C[i], fontsize=7.7, fontweight='bold')
            a.set_xlim(-0.54, 2.54)
            a.set_xticks(range(3), ALG)
            yscale(a, (0, 4650), [0, 1000, 2000, 3000, 4000],
                lang('Normalized AUC', '归一化曲线下面积') if j == 0 else '', j > 0)
        save(fig, '图05_样本效率')

    def runtime():
        fig, ax = panels(category=True)
        c0, c1 = ('#BDD3E7', '#31577B')
        legend(fig, [Patch(facecolor=c0), Patch(facecolor=c1)],
            [lang('Rollout & overhead', '采样与其他开销'), lang('Policy & value updates', '策略与价值网络更新')])
        for j, e in enumerate(ENV):
            a = ax[j]
            for i, k in enumerate(ALG):
                t = samples('main', e, k, 'elapsed_s')
                v = samples('main', e, k, 'total_update_s').mean()
                a.bar(i, t.mean() - v, width=0.59, color=c0)
                a.bar(i, v, bottom=t.mean() - v, width=0.59, color=c1)
                a.annotate(f'{t.mean():.0f}', (i, t.mean()), xytext=(0, 4), textcoords='offset points',
                    ha='center', fontweight='bold', color=ink, fontsize=7.8)
                a.text(i, t.mean() - 0.5 * v, f'{v / t.mean():.0%}', ha='center', va='center',
                    color='white', fontsize=7.3)
            a.set_xlim(-0.54, 2.54)
            a.set_xticks(range(3), ALG)
            yscale(a, (0, 535), [0, 100, 200, 300, 400, 500],
                lang('Training time (s)', '训练耗时（秒）') if j == 0 else '', j > 0)
        save(fig, '图08_耗时构成')

    def stability():
        fig, ax = panels()
        legend(fig, handles(), ALG)
        for j, e in enumerate(ENV):
            a = ax[j]
            for i, k in enumerate(ALG):
                x, y, _ = curve('main', e, k, 'eval_return')
                panel_ids = stat['main', e, k]['ids'].split(';')
                mat = np.array([perseed[rid] for rid in panel_ids])
                # 各自减去同一次训练最后5个评估点的均值。
                v = mat[:, -5:] - mat[:, -5:].mean(axis=1, keepdims=True)
                np.testing.assert_allclose(v.std(axis=1, ddof=1), samples('main', e, k, 'late_eval_sd'))
                for z in v:
                    a.plot(x[-5:], z, color=C[i], lw=0.65, alpha=0.28)
                a.plot(x[-5:], v.mean(axis=0), **stroke(i))
            a.set_xlim(0.795, 1.005)
            a.axhline(0, color='#637182', lw=0.57, zorder=0)
            a.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0], ['0.80', '0.85', '0.90', '0.95', '1.00'])
            a.set_xlabel(lang('Environment steps (×10⁶)', '环境交互步数（百万）'))
            yscale(a, (-2050, 2050), [-2000, -1000, 0, 1000, 2000],
                lang('Return − late mean', '回报与后期均值之差') if not j else '', j > 0)
        save(fig, '图18_后期回报偏差')

    def sensitivity(g):
        is_t = g == 'kl'
        pal = S.copy()
        pal[1] = C[1] if is_t else C[2]
        keys = data.sweeps[g]
        symbol = 'δ' if is_t else 'ε'
        algo = 'TRPO' if is_t else 'PPO'
        titles = [lang('Evaluation return', '评估回报'),
            lang('Line-search KL', '线搜索 KL') if is_t else lang('Joint KL', '联合 KL'),
            lang('Final return', '最终回报')]
        fig, ax = panels(titles, uneven=True)
        legend(fig, handles(pal), [f'{algo}   {symbol} = {k}' for k in keys], 0.522)
        e = ENV[0]
        learning(ax[0], g, e, keys, pal)
        yscale(ax[0], (-210, 4400), [0, 1000, 2000, 3000, 4000])
        xsteps(ax[1])
        for i, k in enumerate(keys):
            x, y, _ = curve(g, e, k, 'constraint_kl' if is_t else 'kl')
            klline(ax[1], x, y, i, pal)
            if is_t:
                ax[1].axhline(float(k), lw=0.75, ls=(0, (2, 2)), color=pal[i], alpha=0.95)
        if is_t:
            yscale(ax[1], (0, 0.022), [0, 0.005, 0.01, 0.015, 0.02])
        else:
            yscale(ax[1], (0, 0.1), [0, 0.025, 0.05, 0.075, 0.1])
        a = ax[2]
        vals = np.stack([samples(g, e, k, 'final_return') for k in keys])
        for r in vals.T:
            a.plot(range(3), r, color='#A3B1BC', lw=0.7, alpha=0.9, zorder=1, marker='o', ms=3, mfc='white')
        for i, k in enumerate(keys):
            a.plot(i, vals[i].mean(), marker='D', color=pal[i], ms=5, mec='white', mew=0.5, zorder=5)
            a.annotate(f'{vals[i].mean():,.0f}', (i, max(vals[i])), xytext=(0, 6),
                textcoords='offset points', ha='center', color=pal[i], fontsize=7.6, fontweight='bold')
        a.set_xlim(-0.35, 2.35)
        a.set_xticks(range(3), keys)
        a.set_xlabel(lang('KL limit δ', 'KL 阈值 δ') if is_t else lang('Clip range ε', '截断系数 ε'))
        yscale(a, (750, 4260), [1000, 2000, 3000, 4000])
        save(fig, '图25_TRPO阈值实验' if is_t else '图26_PPO截断系数实验')

    def table(is_main):
        fig = plt.figure(figsize=(7.22, 2.99 if is_main else 2.35))
        ax = fig.add_axes([0.006, 0.015, 0.988, 0.97])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        rows = [('main', e, k) for e in ENV for k in ALG] if is_main else [('kl', ENV[0],
            k) for k in data.sweeps['kl']] + [('clip', ENV[0], k) for k in data.sweeps['clip']]
        cols = [0.012, 0.218, 0.383, 0.58, 0.753, 0.918] if is_main else [0.012, 0.19, 0.36, 0.553, 0.755,
            0.922]
        headers = [lang('Task', '任务'), lang('Method', '方法'), lang('Final return', '最终回报'),
            lang('Norm. AUC', '归一化 AUC'), lang('Late SD', '后期波动'),
            lang('Time (s)', '耗时（秒）')] if is_main else [lang('Method', '方法'), lang('Setting', '参数'),
            lang('Final return', '最终回报'), lang('Norm. AUC', '归一化 AUC'), lang('Late SD', '后期波动'),
            lang('Mean KL*', '平均 KL*')]
        total = len(rows) + 1
        ax.set_ylim(total + 0.13, -0.07)

        def rule(y, w, c=ink):
            ax.plot([0, 1], [y, y], color=c, lw=w, solid_capstyle='butt')
        rule(0, 1.15)
        rule(1, 0.62)
        rule(total, 1.15)
        for i, h in enumerate(headers):
            ax.text(cols[i], 0.5, h, ha='center' if i else 'left', va='center', fontsize=8.75,
                fontweight='bold')
        for i, (g, e, k) in enumerate(rows):
            if i and (not i % 3):
                rule(i + 1, 0.5, '#82909B')
            r = stat[g, e, k]

            def fmt(field, dec=0):
                return f"{float(r[field + '_mean']):,.{dec}f} ± {float(r[field + '_sd']):,.{dec}f}"
            group = rows[i // 3 * 3:i // 3 * 3 + 3]
            vals = [(e if is_main else 'TRPO' if g == 'kl' else 'PPO') if i % 3 == 1 else '',
                k if is_main else ('δ = ' if g == 'kl' else 'ε = ') + k, fmt('final_return'),
                fmt('auc_per_step'), fmt('late_eval_sd'),
                fmt('elapsed_s', 1) if is_main else f"{float(r['constraint_kl_mean_mean' if g == 'kl' else 'kl_mean_mean']):.5f}"]
            for j, s in enumerate(vals):
                best = False
                if j in [2, 3]:
                    key = ['final_return_mean', 'auc_per_step_mean'][j - 2]
                    best = float(r[key]) == max((float(stat[row][key]) for row in group))
                ax.text(cols[j], i + 1.51, s, ha='center' if j else 'left', va='center',
                    fontfamily=SER if j > 1 else SAN, fontweight='bold' if best else 'normal',
                    fontsize=9.2 if j > 1 else 8.5)
        save(fig, '表04_主实验' if is_main else '表07_参数实验')
    overview()
    final()
    klfig()
    efficiency()
    runtime()
    stability()
    sensitivity('kl')
    sensitivity('clip')
    table(True)
    table(False)
