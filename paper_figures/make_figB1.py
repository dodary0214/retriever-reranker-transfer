"""Appendix figure (Fig. 6 of the manuscript): C1 reversal rates by correctness of the base pair order.
Inputs: $PAPER_FIG_SRC/figures/fig4_values.csv (panel b rows) and $RRT_CONTROLLED_RESULTS/per_unit_<model>.parquet.
Output: $RRT_OUT/paper_figures/FigB1.pdf (0.7 x 372 TeX pt x 58 mm), included at 0.7\\textwidth."""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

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
V4 = os.path.join(SRC, 'figures', 'fig4_values.csv')
PU = os.path.join(CONTROLLED_RESULTS, 'per_unit_{}.parquet')
OUT = os.path.join(FIGDIR, 'FigB1.pdf')
MODELS = [('RankZephyr-7B', 'RankZephyr', 'zephyr', -0.15), ('FIRST-7B', 'FIRST', 'first', 0.15)]
CONDS = ['R', 'C0', 'C1', 'C2', 'C3', 'C4', 'C5']
XPOS = {'R': -0.12, 'C0': 1, 'C1': 2.5, 'C2': 3.5, 'C3': 4.5, 'C4': 5.5, 'C5': 6.5}
# Spec labels; C1-C5 wrapped once more at the hyphen/plus (same words) because at 7 pt the two-line forms
# (up to 39.6 pt wide) do not fit the ~30 pt per condition available at a 3:1 width ratio of 372 pt.
TICK = {'R': 'repeat\n(R)', 'C0': 'reorder\n(C0)', 'C1': 'same-\ngrade\n(C1)', 'C2': 'any-\ngrade\n(C2)',
        'C3': 'query-\nsim.\n(C3)', 'C4': 'doc-A-\nsim.\n(C4)', 'C5': 'C1+\nreorder\n(C5)'}

v4 = pd.read_csv(V4)

# ---------------------------------------------------------------- absolute-rate CI (existing bootstrap definition)
NB = 10000
CI = {}
for name, csvname, tag, _ in MODELS:
    u = pd.read_parquet(PU.format(tag))
    q4 = sorted(u.qid.unique())
    idx = np.random.default_rng(0).integers(0, len(q4), size=(NB, len(q4)))
    pm = u.groupby(['qid', 'pair_id', 'cond']).rev.mean().reset_index()
    s_ = pm.pivot_table(index='qid', columns='cond', values='rev', aggfunc='sum').reindex(q4).fillna(0)
    n_ = pm.pivot_table(index='qid', columns='cond', values='rev', aggfunc='count').reindex(q4).fillna(0)
    b = s_.values[idx].sum(1) / n_.values[idx].sum(1)
    for j, c in enumerate(s_.columns):
        lo, hi = np.nanpercentile(b[:, j], [2.5, 97.5])
        CI[(csvname, c)] = (s_[c].sum() / n_[c].sum(), lo, hi)
        row = v4[(v4.panel == 'a') & (v4.model == csvname) & (v4.cond == c)].iloc[0]
        assert np.allclose([row.rate, row.lo, row.hi], CI[(csvname, c)], atol=1e-12), (csvname, c)

ps.setup()
fig = plt.figure(figsize=(ps.WIDTH_IN['single'], 58 * ps.MM))
bb = fig.add_axes([0.16, 0.25, 0.50, 0.65])
markers = []
for i, (name, csvname, tag, _) in enumerate(MODELS):
    col, mk = ps.MODEL_COLORS[name], ps.MODEL_MARKERS[name]
    ns = {}
    for base, dx, filled in (('base wrong', -0.15, False), ('base correct', 0.15, True)):
        r = v4[(v4.panel == 'b') & (v4.model == csvname) & (v4.base == base)].iloc[0]
        ps.errorbar(bb, 1.2 * i + dx, 100 * r.rate, 100 * r.lo, 100 * r.hi, col, mk, filled=filled)
        ns[base] = int(r.n_pairs)
    tr = blended_transform_factory(bb.transData, bb.transAxes)
    bb.text(1.2 * i, -0.16, f'n = {ns["base wrong"]}/{ns["base correct"]}', transform=tr, ha='center', va='top',
            fontsize=ps.FONT_SIZE, color=ps.MID)
bb.set_xlim(-0.38, 1.62)
bb.set_ylim(0, 40)
bb.set_xticks([0, 1.2], ['RankZephyr-7B', 'FIRST-7B'])
bb.set_ylabel('pairs reversed in C1 (%)')
bb.text(0.0, 1.04, 'C1 reversals by base call', transform=bb.transAxes, ha='left', va='bottom', fontsize=ps.PANEL_SIZE, color=ps.INK)
hb = [Line2D([], [], marker='o', ls='', color=ps.INK, mfc='white', ms=4.2, label='base call wrong'),
      Line2D([], [], marker='o', ls='', color=ps.INK, ms=4.2, label='base call correct')]
bb.legend(handles=hb, loc='center left', bbox_to_anchor=(1.03, 0.5), ncol=1, handlelength=1.0)
labels = []
for name, csvname, tag, _ in MODELS:
    mm = 'RZ' if tag == 'zephyr' else 'FIRST'
    for base, w in (('base wrong', 'ConeWrong'), ('base correct', 'ConeCorrect')):
        r = v4[(v4.panel == 'b') & (v4.model == csvname) & (v4.base == base)].iloc[0]
        labels.append((f'{100 * r.rate:.1f}', f'ctrl{mm}{w}'))
        labels.append((f'[{100 * r.lo:.1f}, {100 * r.hi:.1f}]', f'ctrl{mm}{w}CI'))
rep = figcheck.report('FigB1', fig, markers, labels, out=f'{OUT}.check.json')
fig.savefig(OUT.replace('.pdf', '.png'), dpi=300)
ps.save(fig, OUT)
print({k: v for k, v in rep.items() if k != 'label_check'}); print('label mismatches:', [x for x in rep.get('label_check', []) if not x[3]])
