"""Render learned session retriever figures using only packaged numerical files."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '04_Experiments' / 'unified' / 'results'
MAIN_FIG = HERE.parent / '01_Manuscript' / 'figures'
SUPP_FIG = HERE.parent / '02_Supplementary' / 'figures'
MAIN_FIG.mkdir(parents=True, exist_ok=True)
SUPP_FIG.mkdir(parents=True, exist_ok=True)

BLUE = '#0072B2'
VERM = '#D55E00'
GREEN = '#009E73'
SKY = '#56B4E9'
ORANGE = '#E69F00'
INK = '#222B35'
SLATE = '#64748B'
GRID_C = '#CBD5E1'
NEG_SHADE = '#FFF1EC'

plt.rcParams.update({
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8.6,
    'axes.titlesize': 9.8,
    'axes.titleweight': 'bold',
    'axes.titlepad': 8,
    'axes.labelsize': 8.6,
    'axes.labelpad': 4,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': SLATE,
    'axes.linewidth': 0.8,
    'axes.labelcolor': INK,
    'axes.facecolor': '#FFFFFF',
    'figure.facecolor': '#FFFFFF',
    'text.color': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.labelsize': 8.0,
    'ytick.labelsize': 8.0,
    'legend.frameon': False,
    'legend.fontsize': 7.8,
    'axes.axisbelow': True,
})


def save(fig: plt.Figure, name: str, target_dir: Path) -> None:
    for ext in ('pdf', 'svg'):
        fig.savefig(HERE / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
    fig.savefig(HERE / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
    shutil.copy(HERE / f'{name}.pdf', target_dir / f'{name}.pdf')
    plt.close(fig)


def make_07_neural() -> None:
    d = pd.read_csv(BASE / 'designs.csv').query("design == 'W'").set_index('ds')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, layout='constrained')
    for i, (ds, title_s) in enumerate([
        ('LC', 'A   LoCoMo sessions (n = 1,368)'),
        ('LM', 'B   LongMemEval-S sessions (n = 451)'),
    ]):
        ax = axs[i]
        x = pd.read_csv(BASE / f'path_{ds}.csv')
        events = np.arctan(x.theta.to_numpy()[1::2])
        vals = x.neural.to_numpy() * 100.0
        ax.set_title(title_s, loc='left')
        ax.axhspan(-0.32, 0.0, color=NEG_SHADE, zorder=0)
        ax.axhline(0, ls='--', lw=0.95, color=INK, zorder=1)
        ax.grid(axis='y', color=GRID_C, alpha=0.45, lw=0.6)
        ax.stairs(vals[::2], np.r_[-np.pi / 2, events, np.pi / 2], baseline=None, lw=1.7, color=BLUE, zorder=2)
        for j, t in enumerate(events):
            if vals[2 * j + 1] not in vals[2 * j : 2 * j + 3 : 2]:
                ax.plot(t, vals[2 * j + 1], '.', color=BLUE, ms=4.0, zorder=3)
        d_val = 100.0 * float(d.loc[ds, 'D_neural'])
        h_val = 100.0 * float(d.loc[ds, 'H_neural'])
        h_x = float(np.arctan(d.loc[ds, 'tilt']))
        ax.plot(0.0, d_val, marker='o', mfc='#FFFFFF', mec=INK, mew=1.4, ms=6.8, zorder=4)
        ax.plot(h_x, h_val, marker='D', mfc=VERM, mec='#FFFFFF', mew=0.7, ms=5.8, zorder=5)
        if ds == 'LC':
            ax.annotate(f'D & H: {h_val:+.2f} pp\n(no reversal)', xy=(h_x, h_val), xytext=(0.22, 0.48),
                        arrowprops=dict(arrowstyle='->', color=VERM, lw=0.9), fontsize=7.4, color=VERM, fontweight='bold')
        else:
            d_txt = f'D: {d_val:.2f} pp'.replace('-', '\u2212')
            h_txt = f'H: {h_val:+.2f} pp'.replace('-', '\u2212')
            ax.annotate(d_txt, xy=(0.0, d_val), xytext=(-0.65, -0.14),
                        arrowprops=dict(arrowstyle='->', color=INK, lw=0.8), fontsize=7.3, color=INK)
            ax.annotate(h_txt, xy=(h_x, h_val), xytext=(0.38, -0.105),
                        arrowprops=dict(arrowstyle='->', color=VERM, lw=0.8), fontsize=7.3, color=VERM, fontweight='bold',
                        bbox=dict(facecolor=NEG_SHADE, edgecolor='none', pad=0.6))
        ax.set(
            xlim=(-1.59, 1.59),
            ylim=(-0.30, 0.67),
            yticks=np.arange(-0.2, 0.61, 0.2),
            xticks=np.arange(-2, 3) * np.pi / 4,
            xticklabels=[r'$-\infty$', '\u22121', '0', '1', r'$+\infty$'],
            xlabel=r'Common tilt $\mu$ (arctan scale)',
        )
    axs[0].set_ylabel('One minus three updates (pp)')
    handles = [
        Line2D([0], [0], color=BLUE, lw=1.7, label='Supported common-tilt sweep'),
        Line2D([0], [0], marker='o', color='none', mfc='#FFFFFF', mec=INK, mew=1.4, ms=6.2, label='Distance (\u03bc = 0)'),
        Line2D([0], [0], marker='D', color='none', mfc=VERM, mec='#FFFFFF', ms=5.8, label='Balance (H)'),
    ]
    fig.legend(handles=handles, ncol=3, loc='outside lower center', columnspacing=1.3, handletextpad=0.4)

    save(fig, '07_neural', MAIN_FIG)


def make_S2_learned_mrr_seeds() -> None:
    mrr = pd.read_csv(BASE / 'mrr.csv')
    net = pd.read_csv(BASE / 'networks.csv')

    fig = plt.figure(figsize=(7.3, 4.1), layout='constrained')
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[1.0, 1.0], wspace=0.14, hspace=0.14)
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0])
    ax_b = fig.add_subplot(gs[:, 1])

    models = [('pred', 'NBFNet'), ('attention', 'GATv2'), ('hybrid', 'GATv2+BM25')]
    depths = [('mrr1', '1-update', BLUE, 'o', 0.20), ('mrr3', '3-update', VERM, 's', 0.0), ('no3', '3-upd (del.)', GREEN, '^', -0.20)]

    for ax, ds, title_s, xlim in [
        (ax_a1, 'LC', 'A1   LoCoMo session MRR (n = 1,536)', (0.535, 0.782)),
        (ax_a2, 'LM', 'A2   LongMemEval-S MRR (n = 458)', (0.875, 0.945)),
    ]:
        ax.set_title(title_s, loc='left')
        sub = net[(net.ds == ds) & (net.seed == 'mean')].set_index('model')
        e5_ref = float(mrr.loc[mrr.ds == ds, 'e5'].iloc[0])
        bm_ref = float(mrr.loc[mrr.ds == ds, 'bm'].iloc[0])
        hyb_ref = float(sub.loc['pred', 'fusion'])

        ax.axvline(e5_ref, ls=':', color=SLATE, lw=1.0, zorder=1)
        ax.axvline(hyb_ref, ls='--', color=INK, lw=1.0, zorder=1)
        if ds == 'LC':
            ax.axvline(bm_ref, ls='-.', color=ORANGE, lw=1.0, zorder=1)
            ax.text(bm_ref - 0.003, 0.10, f'BM25\n{bm_ref:.3f}', ha='right', va='bottom', fontsize=6.6, color=ORANGE)
            ax.text(e5_ref + 0.002, 2.38, f'E5 {e5_ref:.3f}', ha='left', va='top', fontsize=6.6, color=SLATE)
        else:
            # Place E5 reference annotation cleanly below GATv2 row, clear of 0.9277 and 0.9078 labels
            ax.text(e5_ref - 0.0014, 0.48, f'E5\n{e5_ref:.3f}', ha='right', va='center', fontsize=6.6, color=SLATE)
        ax.text(hyb_ref + 0.002, 0.10, f'E5+BM25\n{hyb_ref:.3f}', ha='left', va='bottom', fontsize=6.6, color=INK)

        for y_idx, (m_key, _) in enumerate(models):
            row = sub.loc[m_key]
            for col_k, d_lbl, col, mark, off in depths:
                val = float(row[col_k])
                ax.plot(val, y_idx + off, mark, color=col, ms=4.8, zorder=3,
                        label=d_lbl if (ds == 'LC' and y_idx == 0) else None)
                if ds == 'LM' and m_key == 'hybrid' and col_k in ('mrr1', 'mrr3'):
                    ax.text(val - 0.0014, y_idx + off, f'{val:.4f}', va='center', ha='right', fontsize=6.5, color=col)
                else:
                    ax.text(val + (0.0035 if ds == 'LC' else 0.0012), y_idx + off, f'{val:.4f}',
                            va='center', ha='left', fontsize=6.5, color=col)
        ax.set(yticks=range(3), yticklabels=[lbl for _, lbl in models], xlim=xlim, ylim=(-0.55, 2.55))
        ax.grid(axis='x', color=GRID_C, alpha=0.4, lw=0.55)
    ax_a2.set_xlabel('Full-list MRR')
    ax_a2.legend(handles=ax_a1.get_legend_handles_labels()[0], labels=ax_a1.get_legend_handles_labels()[1],
                 loc='upper left', ncol=1, handletextpad=0.25, fontsize=6.8, frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C)

    ax_b.set_title('B   Seed vs. ensemble credits (Rule W)', loc='left')
    ax_b.axvline(0, ls='--', color=INK, lw=0.95, zorder=1)
    y_rows = [
        ('LC', 'pred', 'Dsum', 'LC NBFNet (Dist.)'),
        ('LC', 'pred', 'Hsum', 'LC NBFNet (Bal.)'),
        ('LC', 'attention', 'Dsum', 'LC GATv2 (D/H)'),
        ('LC', 'hybrid', 'Dsum', 'LC GATv2+BM25'),
        ('LM', 'pred', 'Dsum', 'LM NBFNet (Dist.)'),
        ('LM', 'pred', 'Hsum', 'LM NBFNet (Bal.)'),
        ('LM', 'attention', 'Hsum', 'LM GATv2 (Bal.)'),
        ('LM', 'hybrid', 'Hsum', 'LM GATv2+BM25'),
    ]
    ax_b.axhspan(-0.5, 1.5, color='#EEF6FB', zorder=0)
    seed_styles = [('211', SKY, 'o', -0.14), ('307', GREEN, '^', -0.04), ('401', ORANGE, 's', 0.06)]
    for idx, (ds, mod, col_sum, _) in enumerate(y_rows):
        sub_m = net[(net.ds == ds) & (net.model == mod)].set_index('seed')
        s_vals = [float(sub_m.loc[s, col_sum]) for s, _, _, _ in seed_styles]
        ens_val = float(sub_m.loc['mean', col_sum])
        ax_b.plot([min(s_vals + [ens_val]), max(s_vals + [ens_val])], [idx, idx], color='#CBD5E1', lw=1.8, zorder=2)
        for s, col, mark, off in seed_styles:
            ax_b.plot(float(sub_m.loc[s, col_sum]), idx + off, mark, color=col, ms=4.5, zorder=3,
                      label=f'Seed {s}' if idx == 0 else None)
        ax_b.plot(ens_val, idx + 0.14, 'D', color=VERM, mec='#FFFFFF', mew=0.6, ms=5.6, zorder=5,
                  label='Ensemble' if idx == 0 else None)

    ax_b.annotate('Seeds \u22121, \u22122, \u22123\nvs Ensemble +4', xy=(3.85, 0.14), xytext=(-5.5, 2.35),
                  arrowprops=dict(arrowstyle='->', color=VERM, lw=0.95), fontsize=7.0, color=VERM, fontweight='bold',
                  bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.85, pad=1.2))
    ax_b.set(
        yticks=range(len(y_rows)),
        yticklabels=[lbl for _, _, _, lbl in y_rows],
        xlim=(-5.8, 5.2),
        ylim=(len(y_rows) + 1.05, -0.6),
        xlabel='Net credits (One \u2212 Three updates)',
    )
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)
    ax_b.legend(loc='lower left', ncol=2, handletextpad=0.25, columnspacing=0.8, fontsize=6.9,
                frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C)

    save(fig, 'S2_learned_mrr_seeds', SUPP_FIG)


def main() -> None:
    make_07_neural()
    make_S2_learned_mrr_seeds()


if __name__ == '__main__':
    main()
