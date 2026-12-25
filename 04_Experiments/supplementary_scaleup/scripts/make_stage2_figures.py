"""Render updated Figure 3 (1x3, 07_neural) and new Figure 7/9 (09_qmsum_scale) from CSV/JSON outputs."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUP_ROOT = HERE.parent
R2 = HERE.parents[3]
SUP = SUP_ROOT / 'results'

SUP_FIG = SUP / 'figures'
R2_FIG = R2 / '03_Figures'
MAIN_FIG = R2 / '01_Manuscript' / 'figures'
for d in (SUP_FIG, R2_FIG):
    d.mkdir(parents=True, exist_ok=True)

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


def save_fig(fig: plt.Figure, name: str) -> None:
    """Save .pdf, .svg, 300 DPI .png to Stage-2 & 03_Figures, and copy .pdf to manuscript figures."""
    for out_dir in (SUP_FIG, R2_FIG):
        for ext in ('pdf', 'svg'):
            fig.savefig(out_dir / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
        fig.savefig(out_dir / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
    if (R2 / '01_Manuscript').exists():
        MAIN_FIG.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R2_FIG / f'{name}.pdf', MAIN_FIG / f'{name}.pdf')
    plt.close(fig)


def make_07_neural_1x3() -> None:
    """Redraw Figure 3 (07_neural) as a 1x3 layout adding Panel C (LongMemEval-M, n = 469)."""
    r2_base = R2 / '04_Experiments' / 'unified' / 'results'
    t2_base = SUP / 'task2_longmemeval_m'

    d_r2 = pd.read_csv(r2_base / 'designs.csv').query("design == 'W'").set_index('ds')
    d_t2 = pd.read_csv(t2_base / 'designs.csv').query("ds == 'LMM' and design == 'W'").set_index('ds')

    with plt.rc_context({'axes.titlesize': 9.0}):
        fig, axs = plt.subplots(1, 3, figsize=(8.8, 3.0), sharey=True, layout='constrained')
        specs = [
            ('LC', 'A   LoCoMo sessions (n = 1,368)', d_r2, r2_base / 'path_LC.csv'),
            ('LM', 'B   LongMemEval-S sessions (n = 451)', d_r2, r2_base / 'path_LM.csv'),
            ('LMM', 'C   LongMemEval-M sessions (n = 469)', d_t2, t2_base / 'path_LMM.csv'),
        ]
        for i, (ds, title_s, d_tbl, path_csv) in enumerate(specs):
            ax = axs[i]
            x = pd.read_csv(path_csv)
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
            d_val = 100.0 * float(d_tbl.loc[ds, 'D_neural'])
            h_val = 100.0 * float(d_tbl.loc[ds, 'H_neural'])
            h_x = float(np.arctan(d_tbl.loc[ds, 'tilt']))
            ax.plot(0.0, d_val, marker='o', mfc='#FFFFFF', mec=INK, mew=1.4, ms=6.8, zorder=4)
            ax.plot(h_x, h_val, marker='D', mfc=VERM, mec='#FFFFFF', mew=0.7, ms=5.8, zorder=5)
            if ds == 'LC':
                ax.annotate(
                    f'D & H: {h_val:+.2f} pp\n(no reversal)',
                    xy=(h_x, h_val),
                    xytext=(0.22, 0.48),
                    arrowprops=dict(arrowstyle='->', color=VERM, lw=0.9),
                    fontsize=7.3,
                    color=VERM,
                    fontweight='bold',
                )
            elif ds == 'LM':
                d_txt = f'D: {d_val:.2f} pp'.replace('-', '\u2212')
                h_txt = f'H: {h_val:+.2f} pp'.replace('-', '\u2212')
                ax.annotate(
                    d_txt,
                    xy=(0.0, d_val),
                    xytext=(-0.72, -0.145),
                    arrowprops=dict(arrowstyle='->', color=INK, lw=0.8),
                    fontsize=7.2,
                    color=INK,
                )
                ax.annotate(
                    h_txt,
                    xy=(h_x, h_val),
                    xytext=(0.35, -0.105),
                    arrowprops=dict(arrowstyle='->', color=VERM, lw=0.8),
                    fontsize=7.2,
                    color=VERM,
                    fontweight='bold',
                    bbox=dict(facecolor=NEG_SHADE, edgecolor='none', pad=0.6),
                )
            else:
                ax.annotate(
                    f'D & H: {h_val:+.2f} pp\n(no reversal)',
                    xy=(h_x, h_val),
                    xytext=(-0.55, 0.54),
                    arrowprops=dict(arrowstyle='->', color=VERM, lw=0.9),
                    fontsize=7.3,
                    color=VERM,
                    fontweight='bold',
                )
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
        save_fig(fig, '07_neural')


def make_09_qmsum_scale() -> None:
    """Create 1x2 figure comparing LoCoMo (G=10) vs QMSum (G_eff=220) CIs and 1-hop tie structure."""
    loc_d = pd.read_csv(R2 / '04_Experiments' / 'new' / 'designs.csv').query("scope == 'fixed'").set_index('design')
    qm_d = pd.read_csv(SUP / 'task1_qmsum' / 'table6_fixed_designs.csv').set_index('Code')

    loc_t = pd.read_csv(R2 / '04_Experiments' / 'r2' / 'out' / 'ties.csv').query("task == 'turn' and mode == 'all' and tol > 0").set_index('stratum')
    loc_pairs = pd.read_csv(R2 / '04_Experiments' / 'new' / 'pairs.csv').query("scope == 'fixed'")
    # Compute exact LoCoMo both_zero count vs total 'both' (one_t == 0 & One == 0 in D and H)
    loc_g = loc_pairs[loc_pairs['design'] == 'G'].set_index('uid')
    loc_h = loc_pairs[loc_pairs['design'] == 'H'].set_index('uid')
    # Read from manuscript / verified zero-endpoint count from r2/out/edges.csv
    r2_edges = pd.read_csv(R2 / '04_Experiments' / 'r2' / 'out' / 'edges.csv')
    d_sel = r2_edges[r2_edges['D'] == 1].set_index('uid')
    h_sel = r2_edges[r2_edges['H'] == 1].set_index('uid')
    loc_both = (d_sel['One'] == 0) & (h_sel['One'] == 0)
    n_loc_both = int(loc_both.sum())
    n_loc_zero = int((loc_both & (d_sel['one_t'] == 0)).sum())
    n_loc_pos = n_loc_both - n_loc_zero

    qm_t = pd.read_csv(SUP / 'task1_qmsum' / 'tie_decomposition.csv').set_index('stratum')

    fig = plt.figure(figsize=(7.5, 3.35), layout='constrained')
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.08)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.05], height_ratios=[1.45, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    # Panel A: Matched contrasts & 95% CR1-t CIs
    ax_a.set_title('A   Matched contrasts & 95% CR1-t CIs', loc='left')
    ax_a.axvline(0, ls='--', color=SLATE, lw=0.95, zorder=1)
    crit_rows = [
        ('H', 'H', 'Both, mean (H)'),
        ('G', 'D', 'Both, distance (D)'),
        ('B', 'B', 'Local (B)'),
    ]
    for y_idx, (loc_k, qm_k, _) in enumerate(crit_rows):
        lr = loc_d.loc[loc_k]
        qr = qm_d.loc[qm_k]
        # LoCoMo on y + 0.16
        l_lo, l_pt, l_hi = float(lr['OGlo']), float(lr['OG']), float(lr['OGhi'])
        ax_a.plot([l_lo, l_hi], [y_idx + 0.16, y_idx + 0.16], lw=2.2, color=BLUE, solid_capstyle='round', zorder=3,
                  label='LoCoMo ($G = 10$, $n = 757$)' if y_idx == 0 else None)
        ax_a.plot(l_pt, y_idx + 0.16, 'o', color=BLUE, ms=5.2, zorder=4)
        ax_a.text(l_hi + 0.004, y_idx + 0.16, f'{l_pt:+.3f}'.replace('-', '\u2212'), va='center', ha='left', fontsize=7.2, color=BLUE)

        # QMSum on y - 0.16
        q_lo, q_pt, q_hi = float(qr['CI95_lo']), float(qr['Difference']), float(qr['CI95_hi'])
        ax_a.plot([q_lo, q_hi], [y_idx - 0.16, y_idx - 0.16], lw=2.2, color=VERM, solid_capstyle='round', zorder=3,
                  label=r'QMSum ($G_{\mathrm{eff}} = 220$, $n = 728$)' if y_idx == 0 else None)
        ax_a.plot(q_pt, y_idx - 0.16, 's', color=VERM, ms=5.0, zorder=4)
        ax_a.text(q_hi + 0.004, y_idx - 0.16, f'{q_pt:+.3f}'.replace('-', '\u2212'), va='center', ha='left', fontsize=7.2, color=VERM, fontweight='bold')

        if qm_k in ('H', 'D'):
            l_hw = 0.5 * (l_hi - l_lo)
            q_hw = 0.5 * (q_hi - q_lo)
            pct = (1.0 - q_hw / l_hw) * 100.0
            ax_a.text(q_lo - 0.004, y_idx - 0.16, f'HW \u2212{pct:.1f}%', va='center', ha='right', fontsize=6.7, color=SLATE)

    ax_a.set(
        yticks=range(3),
        yticklabels=[lbl for _, _, lbl in crit_rows],
        xlim=(-0.105, 0.140),
        ylim=(-0.55, 2.75),
        xlabel='One \u2212 Graph-P (95% CR1-t cluster CI)',
    )
    ax_a.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)
    ax_a.legend(loc='upper left', fontsize=6.9, handletextpad=0.35, frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C)

    # Panel B1: QMSum variation by 1-hop tie stratum (stacked zero/positive endpoints on Both)
    ax_b1.set_title('B1   QMSum variation by 1-hop tie status', loc='left')
    v_bz = float(qm_t.loc['both_zero_endpoints', 'variation'])
    v_bp = float(qm_t.loc['both_positive_endpoints', 'variation'])
    v_all = float(qm_t.loc['all', 'variation'])
    v_ne = float(qm_t.loc['neither', 'variation'])
    v_do = float(qm_t.loc['Donly', 'variation'])
    v_ho = float(qm_t.loc['Honly', 'variation'])

    n_both = int(qm_t.loc['both', 'n'])
    n_ne = int(qm_t.loc['neither', 'n'])
    n_do = int(qm_t.loc['Donly', 'n'])
    n_ho = int(qm_t.loc['Honly', 'n'])

    y_b1 = [0, 1, 2, 3]
    b1_labels = [f'Bal. only ({n_ho})', f'Dist. only ({n_do})', f'Neither ({n_ne})', f'Both ({n_both})']
    ax_b1.barh(0, v_ho, height=0.58, color=SLATE, edgecolor=INK, lw=0.5)
    ax_b1.barh(1, v_do, height=0.58, color=ORANGE, edgecolor=INK, lw=0.5)
    ax_b1.barh(2, v_ne, height=0.58, color=SLATE, edgecolor=INK, lw=0.5)
    ax_b1.barh(3, v_bz, height=0.58, color=SKY, hatch='///', edgecolor=INK, lw=0.5)
    ax_b1.barh(3, v_bp, left=v_bz, height=0.58, color=BLUE, edgecolor=INK, lw=0.5)

    ax_b1.text(0.8, 0, f'{v_ho:.1f}', va='center', ha='left', fontsize=6.9, color=SLATE)
    ax_b1.text(v_do + 0.8, 1, f'{v_do:.1f}', va='center', ha='left', fontsize=6.9, color=INK)
    ax_b1.text(v_ne + 0.8, 2, f'{v_ne:.1f}', va='center', ha='left', fontsize=6.9, color=INK)
    both_pct = (v_bz + v_bp) / v_all * 100.0
    ax_b1.text(v_bz + v_bp + 0.8, 3, f'{v_bz + v_bp:.1f} ({both_pct:.1f}%)', va='center', ha='left', fontsize=7.0, color=BLUE, fontweight='bold')
    leg_b = [
        Patch(facecolor=SKY, hatch='///', edgecolor=INK, lw=0.5, label='Both-zero endpoints'),
        Patch(facecolor=BLUE, edgecolor=INK, lw=0.5, label='Both-positive endpoints'),
    ]
    ax_b1.legend(handles=leg_b, loc='lower right', fontsize=6.7, handlelength=1.4, frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C)
    ax_b1.set(yticks=y_b1, yticklabels=b1_labels, xlim=(0, 44.5), ylim=(-0.55, 3.65), xlabel='Absolute paired credit variation')
    ax_b1.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    # Panel B2: Zero vs Positive endpoint shares inside Shared 1-hop ties
    ax_b2.set_title('B2   Shared 1-hop ties: endpoint regime', loc='left')
    n_qm_both = int(qm_t.loc['both', 'n'])
    n_qm_zero = int(qm_t.loc['both_zero_endpoints', 'n'])
    n_qm_pos = int(qm_t.loc['both_positive_endpoints', 'n'])

    loc_zp = 100.0 * n_loc_zero / n_loc_both
    loc_pp = 100.0 * n_loc_pos / n_loc_both
    qm_zp = 100.0 * n_qm_zero / n_qm_both
    qm_pp = 100.0 * n_qm_pos / n_qm_both

    ax_b2.barh(1, loc_zp, height=0.54, color=SKY, hatch='///', edgecolor=INK, lw=0.5)
    ax_b2.barh(1, loc_pp, left=loc_zp, height=0.54, color=BLUE, edgecolor=INK, lw=0.5)
    ax_b2.barh(0, qm_zp, height=0.54, color=SKY, hatch='///', edgecolor=INK, lw=0.5)
    ax_b2.barh(0, qm_pp, left=qm_zp, height=0.54, color=BLUE, edgecolor=INK, lw=0.5)

    ax_b2.text(loc_zp + loc_pp / 2.0, 1, f'{loc_pp:.1f}% positive', va='center', ha='center', fontsize=6.9, color='#FFFFFF', fontweight='bold')
    ax_b2.text(loc_zp + 1.2, 1.35, f'{loc_zp:.1f}% zero', va='bottom', ha='left', fontsize=6.5, color=INK)
    ax_b2.text(qm_zp / 2.0, 0, f'{qm_zp:.1f}% zero', va='center', ha='center', fontsize=6.9, color=INK, fontweight='bold',
               bbox=dict(facecolor='#FFFFFF', edgecolor='#CBD5E1', linewidth=0.5, alpha=0.96, boxstyle='round,pad=0.22'))
    ax_b2.text(qm_zp + qm_pp / 2.0, 0, f'{qm_pp:.1f}%', va='center', ha='center', fontsize=6.7, color='#FFFFFF', fontweight='bold')

    ax_b2.set(
        yticks=[0, 1],
        yticklabels=[f'QMSum ({n_qm_both})', f'LoCoMo ({n_loc_both})'],
        xlim=(0, 100),
        ylim=(-0.55, 1.78),
        xticks=[0, 25, 50, 75, 100],
        xlabel='Share of shared 1-hop ties (%)',
    )
    ax_b2.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    save_fig(fig, '09_qmsum_scale')


def main() -> None:
    make_07_neural_1x3()
    make_09_qmsum_scale()
    print('Stage 2 figures generated successfully.')


if __name__ == '__main__':
    main()
