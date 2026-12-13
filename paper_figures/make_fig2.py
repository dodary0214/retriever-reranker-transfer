"""Fig. 2: candidate pools (a) and agreement of the best reranker (b).
Inputs: $PAPER_FIG_SRC (default results/summary)/figures/fig2_values.csv, derived/ksets_sets.csv, derived/ksets_groups.csv.
Output: $RRT_OUT/paper_figures/Fig2.pdf (372 TeX pt x 62 mm), included at \\textwidth."""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_style as ps  # noqa: E402
import figcheck  # noqa: E402

REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'src'))
from common import CONTROLLED_RESULTS, OUT as OUT_ROOT  # noqa: E402
SRC = os.environ.get('PAPER_FIG_SRC', os.path.join(REPO, 'results', 'summary'))
FIGDIR = os.path.join(OUT_ROOT, 'paper_figures')
os.makedirs(FIGDIR, exist_ok=True)
FIGV = os.path.join(SRC, 'figures', 'fig2_values.csv')
OUT = os.path.join(FIGDIR, 'Fig2.pdf')

ps.setup()
v2 = pd.read_csv(FIGV)
va = v2[v2.panel == 'a'].set_index('pair')
ks = pd.read_csv(f'{SRC}/derived/ksets_sets.csv')
kg = pd.read_csv(f'{SRC}/derived/ksets_groups.csv')
kg = kg[(kg.scope == 'evaluation') & (kg.subset == 'same_rel')].set_index('k')

fig, (a1, a2) = ps.figure('full', height_mm=62, ncols=2, width_ratios=[1, 1.55], wspace=0.30)
fig.subplots_adjust(left=0.255, right=0.985, top=0.885, bottom=0.40)
MS = 4.2

# ---------------------------------------------------------------- (a) candidate pools
ROWS = [('bm25–splade', 'BM25–SPLADE++'), ('bm25–dense', 'BM25–BGE-base'), ('splade–dense', 'SPLADE++–BGE-base')]
for i, (key, lab) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    r = va.loc[key]
    a1.errorbar(r.jaccard, y, xerr=[[r.jaccard - r.jac_lo], [r.jac_hi - r.jaccard]], fmt='o', ms=MS, color=ps.JACCARD,
                mfc=ps.JACCARD, mec=ps.JACCARD, elinewidth=0.9, capsize=2.0, zorder=3)
    a1.errorbar(r.same_rel, y, xerr=[[r.same_rel - r.same_rel_lo], [r.same_rel_hi - r.same_rel]], fmt='s', ms=MS,
                color=ps.RELSET, mfc='white', mec=ps.RELSET, mew=0.9, elinewidth=0.9, capsize=2.0, zorder=3)
a1.set_yticks(range(len(ROWS)), [lab for _, lab in ROWS][::-1])
a1.set_ylim(-0.6, len(ROWS) - 0.4)
a1.set_xlim(0, 1)
a1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ['0', '0.2', '0.4', '0.6', '0.8', '1'])
a1.set_xlabel('proportion (0–1)')
a1.grid(axis='y', visible=False)
a1.grid(axis='x', visible=True, color=ps.GRID, lw=0.5)
a1.tick_params(axis='y', length=0)
ps.panel_label(a1, 'a', title='Candidate pools')
h1 = [Line2D([], [], marker='o', ls='', color=ps.JACCARD, ms=MS, label='top-100 Jaccard similarity (mean)'),
      Line2D([], [], marker='s', ls='', color=ps.RELSET, mfc='white', ms=MS,
             label='queries with identical relevant set (share)')]
a1.legend(handles=h1, loc='upper left', bbox_to_anchor=(-0.80, -0.31), ncol=1, handlelength=1.0)

# ---------------------------------------------------------------- (b) agreement of the best reranker
rng = np.random.default_rng(0)
for k in (0, 1, 2):
    sub = ks[ks.k == k]
    for _, s in sub.iterrows():
        mem = s.members.split(',')
        x = k - 0.26 + rng.uniform(-0.07, 0.07) if k == 1 else k - 0.26 + rng.uniform(-0.04, 0.04)
        if k == 1:  # FIRST-7B sets: filled up-triangle; RankZephyr-7B sets: open down-triangle
            filled = 'first' in mem
            a2.plot(x, s.kappa_same_rel, '^' if filled else 'v', ms=3.6, color=ps.K_COLORS[k],
                    mfc=ps.K_COLORS[k] if filled else 'white', mec=ps.K_COLORS[k], mew=0.7, zorder=2, clip_on=False)
        else:
            a2.plot(x, s.kappa_same_rel, 'o', ms=3.0, color=ps.K_COLORS[k], alpha=0.55, mew=0, zorder=2, clip_on=False)
    g = kg.loc[k]
    ps.errorbar(a2, k, g.kappa, g.lo, g.hi, ps.K_COLORS[k], ps.K_MARKERS[k], ms=MS)
    a2.annotate(f'{g.kappa:.3f}', (k, g.kappa), xytext=(6, 0), textcoords='offset points', va='center',
                fontsize=ps.FONT_SIZE, color=ps.MID)
# same-input reference: only where measured (sets with RankZephyr-7B in k = 1 and k = 2), one segment per group
si = ks[ks.has_zephyr].groupby('k').same_input_kappa.mean()
for k in (1, 2):
    a2.plot([k - 0.38, k + 0.38], [si[k], si[k]], color=ps.MID, ls=(0, (1, 1.5)), lw=0.8, zorder=1)
a2.annotate('Same-input reference\n(RankZephyr-7B)', xy=(2.38, min(si[1], si[2])), xytext=(0, -2.0),
            textcoords='offset points', ha='right', va='top', fontsize=ps.FONT_SIZE, color=ps.MID,
            linespacing=1.0)
a2.set_xlim(-0.5, 2.5)
a2.set_ylim(0.5, 1.0)
a2.set_xticks([0, 1, 2], ['k = 0\n(1 set)', 'k = 1\n(8 sets)', 'k = 2\n(6 sets)'])
a2.set_ylabel('agreement κ')
ps.panel_label(a2, 'b', title='Agreement of the best reranker')
h2 = [Line2D([], [], marker='^', ls='', color=ps.K_COLORS[1], ms=3.6, mew=0.7, label='k = 1 set with FIRST-7B'),
      Line2D([], [], marker='v', ls='', color=ps.K_COLORS[1], mfc='white', ms=3.6, mew=0.7,
             label='k = 1 set with RankZephyr-7B'),
      Line2D([], [], marker='o', ls='-', color=ps.INK, ms=MS, lw=0.9, label='group mean, 95% CI')]
a2.legend(handles=h2, loc='upper left', bbox_to_anchor=(0.02, -0.28), ncol=1, handlelength=1.0)

# ---------------------------------------------------------------- checks and output
fig.canvas.draw()
rad = MS / 2 * fig.dpi / 72
markers = []
for k in (0, 1, 2):
    x, y = a2.transData.transform((k, kg.loc[k].kappa))
    markers.append((f'group mean k={k}', x, y, rad))
labels = [(f'{kg.loc[k].kappa:.3f}', m) for k, m in zip((0, 1, 2), ('kappaKzeroRel', 'kappaKoneRel', 'kappaKtwoRel'))]
rep = figcheck.report('Fig2', fig, markers, labels, out=OUT + '.check.json')
fig.savefig(OUT.replace('.pdf', '.png'), dpi=600, bbox_inches=None, pad_inches=0)
ps.save(fig, OUT)
print({k: v for k, v in rep.items() if k != 'label_check'})
print('labels:', rep.get('label_check', []))
print('same-input reference (mean over RankZephyr sets):', si.round(4).to_dict())
