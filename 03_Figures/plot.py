"""Render turn, theoretical, bounds, pool, and fairness figures using only packaged numerical files."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
E = O.parent / '04_Experiments'
A = E / 'revision_work' / 'NC_integrated' / 'analysis'
N = E / 'new'
R2 = E / 'r2' / 'out'

MAIN_FIG = O.parent / '01_Manuscript' / 'figures'
SUPP_FIG = O.parent / '02_Supplementary' / 'figures'
MAIN_FIG.mkdir(parents=True, exist_ok=True)
SUPP_FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette on white background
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
        fig.savefig(O / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
    fig.savefig(O / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.06, facecolor='#FFFFFF')
    shutil.copy(O / f'{name}.pdf', target_dir / f'{name}.pdf')
    plt.close(fig)


def make_01_reversal() -> None:
    d = pd.read_csv(N / 'designs.csv').query("scope == 'fixed'").set_index('design')
    rad = json.loads((N / 'radius.json').read_text(encoding='utf-8'))
    z = pd.read_csv(R2 / 'ties.csv').query("task == 'turn' and mode == 'all' and tol > 0").set_index('stratum')
    q = pd.read_csv(R2 / 'bounds.csv').query("goal == 'One' and mode == 'both' and side == 'min' and slack != 'epsilon'")

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(7.2, 5.5), layout='constrained')

    ax_a.set_title('A   Matched questions in LoCoMo (n = 757)', loc='left')
    ax_a.axvline(0, ls='--', color=SLATE, lw=0.95)
    keys_a = [('H', 'Mean target'), ('G', 'Min. distance'), ('B+', 'Tighter local'), ('B', 'Local only')]
    for i, (key, _) in enumerate(keys_a):
        row = d.loc[key]
        col = VERM if key == 'H' else BLUE
        ax_a.plot([row.OGlo, row.OGhi], [i, i], lw=2.2, color=col, solid_capstyle='round')
        ax_a.plot(row.OG, i, 's' if key == 'H' else 'o', color=col, ms=5.5, zorder=4)
        ax_a.text(row.OGhi + 0.005, i, f'{row.OG:+.3f}', va='center', ha='left', fontsize=7.6,
                  color=col, fontweight='bold' if key == 'H' else 'normal')
    ax_a.set_yticks(range(4), [lbl for _, lbl in keys_a])
    ax_a.set(xlabel='One \u2212 Graph-P (95% CR1-t cluster CI)', xlim=(-0.105, 0.135), ylim=(-0.6, 3.6))
    ax_a.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    ax_b.set_title('B   Where the net shift occurs (194 swaps)', loc='left')
    ax_b.axhspan(2.55, 3.45, color='#EEF6FB', zorder=0)
    ax_b.axvline(0, ymin=0.0, ymax=0.86, ls='--', color=SLATE, lw=0.95, zorder=1)
    strata = [('Honly', 'Balance only'), ('Donly', 'Distance only'), ('neither', 'Neither'), ('both', 'Both')]
    for j, (key, _) in enumerate(strata):
        row = z.loc[key]
        ax_b.plot([row.D, row.H], [j, j], lw=2.0, color='#B0BAC5', zorder=2)
        ax_b.plot(row.D, j - 0.11, 'o', color=BLUE, ms=5.2, zorder=4, label='Distance (D)' if j == 0 else None)
        ax_b.plot(row.H, j + 0.11, 's', color=VERM, ms=5.0, zorder=5, label='Balance (H)' if j == 0 else None)
        sh = float(row['shift'])
        sh_txt = '0.0' if abs(sh) < 1e-9 else f'{sh:+.1f}'
        ax_b.text(49.5, j, sh_txt, ha='left', va='center', fontsize=7.8,
                  fontweight='bold' if key == 'both' else 'normal',
                  color=VERM if key == 'both' else INK)
    ax_b.text(49.5, 3.55, 'Shift', ha='left', va='bottom', fontsize=7.5, color=SLATE, fontweight='bold')
    ax_b.set(
        yticks=range(4),
        yticklabels=[f"{lbl} ({int(z.loc[k, 'n'])})" for k, lbl in strata],
        xlim=(-34, 68),
        ylim=(-0.55, 4.15),
        xlabel='Net credits by 1-hop tie status',
    )
    leg_1b = ax_b.legend(loc='upper left', ncol=2, handletextpad=0.3, columnspacing=1.0,
                         frameon=True, facecolor='#FFFFFF', framealpha=0.96, edgecolor=GRID_C)
    leg_1b.set_zorder(6)
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    ax_c.set_title('C   Fixed rows, edit cap only', loc='left')
    ax_c.axhspan(-0.09, 0.0, color=NEG_SHADE, zorder=0)
    ax_c.axhline(0, ls='--', color=INK, lw=0.9, zorder=1)
    r_keys = sorted([int(k[6:]) for k in rad if k.startswith('budget') and int(k[6:]) <= 100])
    y_vals = [rad[f'budget{k}']['doubleCredit'] / 1514.0 for k in r_keys]
    ax_c.plot(r_keys, y_vals, '-s', color=GREEN, lw=1.8, ms=4.2, zorder=3)
    ax_c.plot(45, -1 / 1514.0, 'D', color=VERM, ms=6.5, zorder=5)
    ax_c.annotate(
        '45 swaps (5.94%)\nfirst reversal (\u22120.5)',
        xy=(45, -1 / 1514.0),
        xytext=(55, 0.025),
        arrowprops=dict(arrowstyle='->', color=VERM, lw=1.1),
        color=VERM,
        fontsize=7.6,
        fontweight='bold',
    )
    ax_c.set(xlabel='Maximum changed negatives', ylabel='Minimum One \u2212 Graph-P', xlim=(-4, 105), ylim=(-0.085, 0.075))
    ax_c.grid(axis='y', color=GRID_C, alpha=0.45, lw=0.6)

    ax_d.set_title('D   Joint distance and balance limits', loc='left')
    ax_d.axhspan(-15, 0, color=NEG_SHADE, zorder=0)
    ax_d.axhline(0, ls=':', color=INK, lw=1.0, zorder=1)
    slacks = ['zero', '1', '2', '3', '4', '5']
    for scope, col, mark, ls, lbl in [
        ('fixed', BLUE, 'o', '--', 'Fixed rows (n = 757)'),
        ('open', VERM, 's', '-', 'Open rows (K = 757)'),
    ]:
        v = q[q.scope == scope].set_index('slack').loc[slacks]
        ax_d.plot(range(6), v.score, marker=mark, color=col, ls=ls, lw=1.8, ms=4.6, label=lbl, zorder=3)
    ax_d.annotate(
        'First sign flip at 4%\n(Fixed \u22123, Open \u22126)',
        xy=(4, -6.0),
        xytext=(1.75, -12.0),
        arrowprops=dict(arrowstyle='->', color=VERM, lw=1.0),
        fontsize=7.4,
        color=VERM,
        fontweight='bold',
    )
    ax_d.set(
        xlabel='Added budget (% of reference scale)',
        ylabel='Minimum net credits',
        xticks=range(6),
        xticklabels=['0', '1', '2', '3', '4', '5'],
        ylim=(-14.5, 45.0),
    )
    ax_d.legend(loc='upper right')
    ax_d.grid(axis='y', color=GRID_C, alpha=0.45, lw=0.6)

    save(fig, '01_reversal', MAIN_FIG)


def make_02_tree() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.7), layout='constrained')

    ax_a.set_title(r'A   Theorem 2 tree witness (all edge weights $w = 2$)', loc='left')
    xy = {'c': (0.0, 1.0), '$u_a$': (-0.95, 0.0), '$u_b$': (0.95, 0.0), 'a': (-0.95, -1.0), 'b': (0.48, -1.0), 'f': (1.42, -1.0)}
    edges = [('c', '$u_a$'), ('c', '$u_b$'), ('$u_a$', 'a'), ('$u_b$', 'b'), ('$u_b$', 'f')]
    for u, v in edges:
        x1, y1 = xy[u]
        x2, y2 = xy[v]
        ax_a.plot([x1, x2], [y1, y2], color=INK, lw=1.35, zorder=1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if u == 'c':
            off = -0.15 if x2 < 0 else 0.15
            ax_a.text(mx + off, my + 0.03, '2', fontsize=7.3, color=SLATE, ha='center', va='center')

    for node, (x, y) in xy.items():
        if node in ('c', 'a'):
            fc, ec, tc = BLUE, BLUE, '#FFFFFF'
        elif node == 'b':
            fc, ec, tc = VERM, VERM, '#FFFFFF'
        else:
            fc, ec, tc = '#EDF2F7', SLATE, INK
        ax_a.scatter(x, y, s=430, facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=3)
        ax_a.text(x, y, node, ha='center', va='center', color=tc, fontsize=8.8, fontweight='bold', zorder=4)

    ax_a.text(-1.26, 0.0, 'unw. deg = 2\n(d = 4, 1/2)', fontsize=7.0, color=BLUE, ha='right', va='center')
    ax_a.text(1.28, 0.0, 'unw. deg = 3\n(d = 6, 1/3)', fontsize=7.0, color=VERM, ha='left', va='center')
    ax_a.text(1.42, -1.32, 'extra leaf', fontsize=7.0, color=SLATE, ha='center', va='top')

    leg_a = [
        Line2D([0], [0], marker='o', color='none', mfc=BLUE, mec=BLUE, ms=6.2, label=r'Seed $c$ / preferred $a$'),
        Line2D([0], [0], marker='o', color='none', mfc=VERM, mec=VERM, ms=6.2, label=r'Diluted leaf $b$'),
        Line2D([0], [0], marker='o', color='none', mfc='#EDF2F7', mec=SLATE, ms=6.2, label='Bridge / extra'),
    ]
    ax_a.legend(handles=leg_a, loc='lower left', bbox_to_anchor=(-0.06, -0.06), ncol=3, handletextpad=0.22, columnspacing=0.6, fontsize=6.9)
    ax_a.set(xlim=(-2.12, 2.22), ylim=(-1.55, 1.32))
    ax_a.axis('off')

    ax_b.set_title(r'B   Even-hop arrival probability from seed $c$', loc='left')
    m = np.arange(1, 6)
    u_vec = np.array([0.5, 0.5])
    vals = []
    for _ in m:
        x = u_vec / np.array([2.0, 3.0])
        vals.append(x)
        u_vec = u_vec - x + 0.5 * x.sum()
    arr = np.array(vals)
    hops = 2 * m
    ax_b.plot(hops, arr[:, 0], '-o', color=BLUE, lw=1.8, ms=5.0, label=r'Leaf $a$ (unw. $\deg(u_a)=2, d=4$)')
    ax_b.plot(hops, arr[:, 1], '--s', color=VERM, lw=1.8, ms=4.8, label=r'Leaf $b$ (unw. $\deg(u_b)=3, d=6$)')
    ax_b.axhline(0.20, ls=':', color=SLATE, lw=0.9)
    ax_b.annotate(f'\u0394 = {arr[0,0]-arr[0,1]:.3f}', xy=(2, (arr[0,0]+arr[0,1])/2), xytext=(2.5, 0.21),
                  fontsize=7.5, color=INK)
    ax_b.annotate(f'\u0394 = {arr[-1,0]-arr[-1,1]:.3f}', xy=(10, (arr[-1,0]+arr[-1,1])/2), xytext=(8.2, 0.235),
                  fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='->', color=SLATE, lw=0.8))
    ax_b.set(xticks=hops, xlabel='Walk length (even hops)', ylabel='Arrival probability', ylim=(0.0, 0.29))
    ax_b.grid(axis='y', color=GRID_C, alpha=0.45, lw=0.6)
    ax_b.legend(loc='lower right')

    save(fig, '02_tree', MAIN_FIG)


def make_03_bounds() -> None:
    p = pd.read_csv(N / 'perturb.csv').query('extra == 0 and depth == 3')

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout='constrained')

    ax_a.set_title('A   Bound slack ECDF (n = 757 pairs, L = 3)', loc='left')
    specs = [
        ('globalB', 'Global', INK, ':'),
        ('visit', 'Visit', VERM, '--'),
        ('adjoint', 'Adjoint', BLUE, '-'),
        ('grouped', 'Grouped', GREEN, '-.'),
    ]
    for col_name, lbl, col, ls in specs:
        y = np.maximum(p[col_name] - p['gap'], 1e-12)
        ax_a.step(np.sort(y), np.arange(1, len(y) + 1) / len(y), where='post', color=col, lw=1.7, ls=ls, label=lbl)
    exact_cnt = int((p['visit'] - p['gap'] <= 1e-12).sum())
    exact_frac = float((p['visit'] - p['gap'] <= 1e-12).mean())
    ax_a.annotate(f'{exact_cnt}/757 ({exact_frac:.1%})\nexact within 1e-12',
                  xy=(1e-12, 0.53), xytext=(2e-10, 0.34),
                  arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.9), fontsize=7.4, color=BLUE)
    ax_a.set(xscale='log', xticks=[1e-12, 1e-8, 1e-4, 1], xlabel='Bound minus actual gap (floored at 1e-12)', ylabel='Cumulative fraction', ylim=(0, 1.04))
    ax_a.grid(axis='both', color=GRID_C, alpha=0.35, lw=0.5)
    leg_3a = ax_a.legend(loc='upper left', ncol=2, columnspacing=0.9, handlelength=1.8,
                         frameon=True, facecolor='#FFFFFF', framealpha=0.95, edgecolor=GRID_C)
    leg_3a.set_zorder(6)

    ax_b.set_title('B   Wall-clock cost per pair (L = 3)', loc='left')
    rows_b = [('direct_ms', 'Direct'), ('global_ms', 'Global'), ('visit_ms', 'Visit'), ('adj_ms', 'Adjoint+Grp')]
    for i, (k, _) in enumerate(rows_b):
        lo, med, hi = p[k].quantile([0.25, 0.50, 0.75])
        col = GREEN if k == 'direct_ms' else BLUE
        ax_b.plot([lo, hi], [i, i], lw=3.2, color=col, solid_capstyle='round')
        ax_b.plot(med, i, 'D', color=INK, ms=4.5, zorder=4)
        ax_b.text(hi + 0.04, i, f'{med:.2f} ms', va='center', fontsize=7.8, color=INK)
    ax_b.set(
        yticks=range(4),
        yticklabels=[lbl for _, lbl in rows_b],
        xlabel='Milliseconds per pair (median and IQR)',
        xlim=(0, p['adj_ms'].quantile(0.75) + 0.55),
        ylim=(-0.6, 3.6),
    )
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    save(fig, '03_bounds', MAIN_FIG)


def make_04_pool() -> None:
    q = json.loads((A / 'coupling_grid.json').read_text(encoding='utf-8'))['summary']
    keys = sorted([k for k in q if k[0].isdigit()], key=float)
    x_vals = [float(k) for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=True, layout='constrained')
    for ax, sub, title_s in zip(axes, ['full', 'real'], ['A   Events and bridges compete', 'B   Events only (bridges filtered)']):
        ax.set_title(title_s, loc='left')
        ax.axvline(0.50, ls=':', color=SLATE, lw=0.95, zorder=1)
        for col, k, ls, lab in [
            (BLUE, 'mech', '-o', 'Graph-P'),
            (VERM, 'recv', '--s', 'Division (D+)'),
            (GREEN, 'recv_tau', '-.^', 'Smoothed (\u03c4)'),
        ]:
            y = [q[key][f'{k}_{sub}'] for key in keys]
            ax.errorbar(x_vals, [r['mean'] for r in y], yerr=[r['se'] for r in y],
                        fmt=ls, color=col, lw=1.7, ms=4.0, capsize=2.2, label=lab, zorder=3)
        ax.set(xlabel='Bridge coupling probability \u03ba', xlim=(-0.04, 1.04), ylim=(-0.02, 0.51))
        ax.grid(axis='y', color=GRID_C, alpha=0.45, lw=0.6)

    axes[0].set_ylabel('FarRecall@5 (mean \u00b1 1 SE, 100 seeds)')
    k050_g_full = q['0.50']['mech_full']['mean']
    k050_d_full = q['0.50']['recv_full']['mean']
    k050_g_real = q['0.50']['mech_real']['mean']
    k050_d_real = q['0.50']['recv_real']['mean']
    axes[0].annotate(f'Graph-P: {k050_g_full:.3f}', xy=(0.50, k050_g_full), xytext=(0.55, 0.448),
                     fontsize=7.2, color=BLUE, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.85))
    axes[0].annotate(f'D+: {k050_d_full:.3f}', xy=(0.50, k050_d_full), xytext=(0.56, 0.068),
                     fontsize=7.2, color=VERM, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=VERM, lw=0.85))
    axes[1].annotate(f'\u03ba = 0.50:\nD+ {k050_d_real:.3f} vs.\nGraph-P {k050_g_real:.3f}',
                     xy=(0.50, k050_g_real), xytext=(0.54, 0.255),
                     fontsize=7.2, color=VERM, fontweight='bold',
                     arrowprops=dict(arrowstyle='->', color=VERM, lw=0.85))
    axes[1].legend(loc='lower right')

    save(fig, '04_pool', MAIN_FIG)


def make_05_common() -> None:
    x = pd.read_csv(N / 'pairs.csv').query("scope == 'native' and design == 'H'")
    j = json.loads((A / 'results.json').read_text(encoding='utf-8'))['heterogeneous_operational']['MB']['pooled']
    z = json.loads((A / 'balanced.json').read_text(encoding='utf-8'))['heterogeneous_operational']['pooled']

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')

    ax_a.set_title('A   Walk-rank differences (n = 757 pairs)', loc='left')
    for k, col, mark, lbl in [(0, VERM, 'x', 'Loss (351)'), (1, BLUE, 'o', 'Win (387)'), (0.5, INK, 's', 'Tie (19)')]:
        v = x[x.G == k]
        ax_a.scatter(v.dz1, v.dz3, s=13, c=col, marker=mark, alpha=0.72, label=lbl, linewidths=0.8)
    ax_a.plot([-0.50, 0.35], [0.50, -0.35], ls='--', color=INK, lw=0.95, zorder=1)
    ax_a.text(0.04, 0.42, r'$\bar{\Delta} > 0$:' + '\n383 / 385 wins', fontsize=7.2, color=BLUE, ha='left', fontweight='bold',
              bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.85, pad=1.2))
    ax_a.text(-0.48, -0.44, r'$\bar{\Delta} < 0$:' + '\n4 / 353 wins', fontsize=7.2, color=VERM, ha='left', fontweight='bold',
              bbox=dict(facecolor='#FFFFFF', edgecolor='none', alpha=0.85, pad=1.2))
    ax_a.set(xlabel=r'First-hop rank diff. $\Delta z_1$ (SD)', ylabel=r'Third-hop rank diff. $\Delta z_3$ (SD)', xlim=(-0.53, 0.53), ylim=(-0.53, 0.53))
    ax_a.grid(color=GRID_C, alpha=0.3, lw=0.5)
    ax_a.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C, fontsize=7.3)

    ax_b.set_title('B   Common assignment endpoints', loc='left')
    ax_b.axvline(0, ymin=0.0, ymax=0.87, ls='--', color=SLATE, lw=0.95, zorder=1)
    contrasts = [('One-G', 'One'), ('Sym-G', 'Sym'), ('PPR-G', 'PPR'), ('Rec-G', 'Rec'), ('Dense-G', 'Dense'), ('Hybrid-G', 'Hybrid')]
    for i, (k, _) in enumerate(contrasts):
        ax_b.plot([j[k][0], j[k][-1]], [i, i], color='#AEB9C6', lw=3.6, solid_capstyle='butt', zorder=2)
        ax_b.plot(z[k], [i, i], color=BLUE, lw=4.8, solid_capstyle='butt', zorder=3)
        ax_b.plot(j[k][2], i, 'D', color=INK, mfc='#FFFFFF', mec=INK, mew=1.2, ms=4.8, zorder=4)
    leg_b = [
        Line2D([0], [0], color='#AEB9C6', lw=3.6, label='Calipers only'),
        Line2D([0], [0], color=BLUE, lw=4.8, label='Both limits'),
        Line2D([0], [0], marker='D', color='none', mfc='#FFFFFF', mec=INK, mew=1.2, ms=4.8, label='Reference'),
    ]
    ax_b.set(yticks=range(6), yticklabels=[lbl for _, lbl in contrasts],
             xlabel='Paired win-rate minus Graph-P', ylim=(-0.6, 6.45), xlim=(-0.155, 0.385))
    leg_5b = ax_b.legend(handles=leg_b, loc='upper center', ncol=3, handletextpad=0.35, columnspacing=0.9, fontsize=7.3,
                         frameon=True, facecolor='#FFFFFF', framealpha=0.96, edgecolor=GRID_C)
    leg_5b.set_zorder(6)
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    save(fig, '05_common', MAIN_FIG)


def make_06_transfer() -> None:
    p_lists = N / 'lists.csv'
    p_long = N / 'long.json'
    p_longx = N / 'long_extra.json'

    c = pd.read_csv(p_lists)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.85), layout='constrained')

    ax_a.set_title('A   LoCoMo turns (all 1,536 queries)', loc='left')
    methods = ['One', 'G', 'Rec', 'Dense']
    labels = ['One hop', 'Graph-P', 'Rec', 'Dense']
    for suf, lbl, col, m, off in [('', 'MiniLM', BLUE, 'o', 0.13), ('5', 'E5-small-v2', VERM, 's', -0.13)]:
        y_vals = [c[f'{x}{suf}'].mean() for x in methods]
        for idx, val in enumerate(y_vals):
            ax_a.plot([0, val], [idx + off, idx + off], color=GRID_C, lw=1.1, zorder=1)
            ax_a.plot(val, idx + off, m, color=col, ms=5.4, label=lbl if idx == 0 else None, zorder=3)
            ax_a.text(val + 0.011, idx + off, f'{val:.3f}', va='center', ha='left', fontsize=7.2, color=col)
    ax_a.set(yticks=range(4), yticklabels=labels, xlim=(0.0, 0.585), ylim=(-0.55, 3.85), xlabel='Mean reciprocal rank (any evidence)')
    ax_a.legend(ncol=2, loc='upper center', handletextpad=0.3)
    ax_a.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    ax_b.set_title('B   LongMemEval-S sessions', loc='left')
    ax_b.axvline(0.0, ls='--', color=SLATE, lw=0.95, zorder=1)
    regs = [('dated', 'Dated (n = 187)'), ('dedup', 'Deduplicated (n = 215)'), ('unique', 'Unique IDs (n = 210)')]
    for i, (reg, _) in enumerate(regs):
        data = json.loads((p_long if reg == 'unique' else p_longx).read_text(encoding='utf-8'))
        sub = [r for r in data if 'walk' in r and r.get('regime', 'unique') == reg]
        assert len(sub) == {'dated': 187, 'dedup': 215, 'unique': 210}[reg], (reg, len(sub))
        lo, m, hi = np.mean([r['walk']['OG'] for r in sub], axis=0) * 100.0
        ax_b.plot([lo, hi], [i, i], color=GREEN, lw=3.0, solid_capstyle='round', zorder=2, label='Attainable range' if i == 0 else None)
        ax_b.plot(m, i, 'D', color=INK, mfc='#FFFFFF', mec=INK, mew=1.2, ms=5.0, zorder=4, label='Closest match' if i == 0 else None)
        ax_b.text(lo - 0.04, i, f'[{lo:.2f}, {hi:.2f}]', ha='right', va='center', fontsize=6.9, color=SLATE)
    ax_b.set(
        yticks=range(3),
        yticklabels=[lbl for _, lbl in regs],
        ylim=(-0.6, 2.85),
        xlim=(-2.25, 0.22),
        xticks=[-2.0, -1.5, -1.0, -0.5, 0.0],
        xlabel='One \u2212 Graph-P (percentage points, pp)',
    )
    ax_b.legend(loc='upper left', ncol=2, handletextpad=0.3, columnspacing=0.9, fontsize=7.3)
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)

    save(fig, '06_transfer', MAIN_FIG)


def make_S4_fairness_open_bounds() -> None:
    met = pd.read_csv(R2 / 'metrics.csv').query("scheme == 'S1' and pool == 'utt' and label == 'primary'").set_index('method')
    cls = pd.read_csv(R2 / 'classes.csv')
    bnd = pd.read_csv(R2 / 'bounds.csv').query("scope == 'open' and mode == 'both' and slack == 'epsilon'").set_index(['goal', 'side'])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.3, 4.0), layout='constrained')

    ax_a.set_title('A   Turn-level fairness & fusion MRR (n = 1,536)', loc='left')
    bars = [
        ('Rec (divisive)', 'Rec', '#8FA3B8', None),
        ('One hop', 'One', BLUE, None),
        ('PPR', 'PPR', BLUE, None),
        ('Graph-P', 'G', BLUE, None),
        ('Dense (no time)', 'NoTime', VERM, '///'),
        ('Dense (with time)', 'Dense', ORANGE, None),
        ('Dense+One (Z)', 'Dense+One', '#74B9E3', None),
        ('Dense+G (Z)', 'Dense+G', '#74B9E3', None),
        ('Dense+PPR (Z)', 'Dense+PPR', '#74B9E3', None),
        ('Dense~PPR (RRF)', 'Dense~PPR', GREEN, None),
        ('BM25 (lexical)', 'BM25', '#94A3B8', None),
        ('NoTime+BM25', 'NoTime+BM25', VERM, '///'),
        ('Dense+BM25', 'Dense+BM25', GREEN, None),
    ]
    y_pos = np.arange(len(bars))
    vals_a = [float(met.loc[k, 'rr']) for _, k, _, _ in bars]
    cols_a = [c for _, _, c, _ in bars]
    hatches_a = [h for _, _, _, h in bars]
    bar_objs = ax_a.barh(y_pos, vals_a, height=0.68, color=cols_a, edgecolor=INK, linewidth=0.5, alpha=0.92)
    for b_obj, h_pat in zip(bar_objs, hatches_a):
        if h_pat:
            b_obj.set_hatch(h_pat)
    for idx, val in enumerate(vals_a):
        ax_a.text(val + 0.008, idx, f'{val:.4f}', va='center', ha='left', fontsize=7.0, color=INK)
    for sep in (3.5, 5.5, 9.5):
        ax_a.axhline(sep, ls=':', color=GRID_C, lw=0.9)
    ax_a.annotate('\u22120.0420\n(time cut)', xy=(0.352, 4.0), xytext=(0.415, 4.15),
                  arrowprops=dict(arrowstyle='->', color=VERM, lw=0.9), fontsize=7.0, color=VERM, fontweight='bold',
                  va='center')
    ax_a.set(yticks=y_pos, yticklabels=[lbl for lbl, _, _, _ in bars], xlim=(0.0, 0.57), xlabel='Full-list MRR')
    ax_a.invert_yaxis()
    ax_a.grid(axis='x', color=GRID_C, alpha=0.4, lw=0.55)

    ax_b.set_title('B   Fixed vs. open matching bounds (credits)', loc='left')
    ax_b.axvline(0, ls='--', color=INK, lw=0.95, zorder=1)

    def get_cls(scope: str, cat: int, goal: str) -> tuple[float, float]:
        sub = cls[(cls.scope == scope) & (cls.category == cat) & (cls.goal == goal)].set_index('side')
        return float(sub.loc['min', 'score']), float(sub.loc['max', 'score'])

    goals = [('One', 'One \u2212 G'), ('Dense', 'Dense \u2212 G'), ('NoTime', 'NoTime \u2212 G'), ('E5', 'E5 \u2212 G')]
    row_labels = []
    y_cursor = 0
    for g_key, g_lbl in goals:
        f_lo, f_hi = get_cls('fixed', 0, g_key)
        o_lo, o_hi = get_cls('open', 0, g_key)
        t_lo = float(bnd.loc[(g_key, 'min'), 'score'])
        t_hi = float(bnd.loc[(g_key, 'max'), 'score'])
        ax_b.plot([o_lo, o_hi], [y_cursor, y_cursor], color='#B9C4D0', lw=3.2, solid_capstyle='butt', zorder=2,
                  label='Open calipers (843\u2192757)' if y_cursor == 0 else None)
        ax_b.plot([f_lo, f_hi], [y_cursor, y_cursor], color=SKY, lw=5.0, solid_capstyle='butt', zorder=3,
                  label='Fixed calipers (757)' if y_cursor == 0 else None)
        ax_b.plot([t_lo, t_hi], [y_cursor, y_cursor], color=BLUE, lw=6.5, solid_capstyle='butt', zorder=4,
                  label='Open tight joint (\u03b5)' if y_cursor == 0 else None)
        ax_b.text(o_hi + 8, y_cursor, f'[{o_lo:g}, {o_hi:g}]', va='center', ha='left', fontsize=6.7, color=SLATE)
        row_labels.append(g_lbl)
        y_cursor += 1

    sep_y = y_cursor - 0.5
    ax_b.axhline(sep_y + 0.05, ls=':', color=SLATE, lw=0.9)
    cat_names = [(1, 'Cat 1: Multi-hop'), (2, 'Cat 2: Temporal'), (3, 'Cat 3: Open-dom.'), (4, 'Cat 4: Single-hop')]
    for cat_id, c_lbl in cat_names:
        o_lo, o_hi = get_cls('open', cat_id, 'Dense')
        f_lo, f_hi = get_cls('fixed', cat_id, 'Dense')
        col = VERM if o_lo < 0 else GREEN
        ax_b.plot([o_lo, o_hi], [y_cursor, y_cursor], color='#B9C4D0', lw=3.2, solid_capstyle='butt', zorder=2)
        ax_b.plot([f_lo, f_hi], [y_cursor, y_cursor], color=col, lw=4.8, solid_capstyle='butt', zorder=3)
        ax_b.text(o_hi + 8, y_cursor, f'[{o_lo:g}, {o_hi:g}]', va='center', ha='left', fontsize=6.7,
                  color=VERM if o_lo < 0 else INK, fontweight='bold' if o_lo < 0 else 'normal')
        row_labels.append(c_lbl)
        y_cursor += 1

    ax_b.text(-105, sep_y + 0.30, 'Open vs. Fixed Dense\u2212G by category:', fontsize=7.0, color=INK, fontweight='bold')
    ax_b.set(yticks=range(len(row_labels)), yticklabels=row_labels, xlim=(-115, 490), ylim=(-0.7, len(row_labels) - 0.2),
             xlabel='Paired net credits (757 matched slots)')
    ax_b.invert_yaxis()
    ax_b.grid(axis='x', color=GRID_C, alpha=0.45, lw=0.6)
    ax_b.legend(loc='center right', bbox_to_anchor=(1.0, 0.29), fontsize=6.9, frameon=True, facecolor='#FFFFFF', edgecolor=GRID_C)

    save(fig, 'S4_fairness_open_bounds', SUPP_FIG)


def main() -> None:
    make_01_reversal()
    make_02_tree()
    make_03_bounds()
    make_04_pool()
    make_05_common()
    make_06_transfer()
    make_S4_fairness_open_bounds()


if __name__ == '__main__':
    main()
