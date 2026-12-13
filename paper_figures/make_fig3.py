"""Fig. 3: controlled reversals in Experiment 2 (absolute rates and paired differences from C0).
Inputs: $PAPER_FIG_SRC/figures/fig4_values.csv (rates, paired differences with 95% CIs, Bonferroni marks) and
$RRT_CONTROLLED_RESULTS/per_unit_<model>.parquet, from which the 95% CI of each absolute rate is recomputed with the
bootstrap of the analysis (pair mean over repetitions, pooled over pairs, 10,000 query resamples, default_rng(0)).
Output: $RRT_OUT/paper_figures/Fig3_controlled.pdf (372 TeX pt x 66 mm), included at \\textwidth."""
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
OUT = os.path.join(FIGDIR, 'Fig3_controlled.pdf')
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
fig = plt.figure(figsize=(ps.WIDTH_IN['full'], 66 * ps.MM))
gs = GridSpec(2, 1, figure=fig, height_ratios=[0.58, 0.42], hspace=0.12, left=0.125, right=0.99, top=0.90, bottom=0.25)
at = fig.add_subplot(gs[0, 0])
ab = fig.add_subplot(gs[1, 0], sharex=at)
markers = []
for name, csvname, tag, dx in MODELS:
    col, mk = ps.MODEL_COLORS[name], ps.MODEL_MARKERS[name]
    for c in CONDS:
        m, lo, hi = (100 * v for v in CI[(csvname, c)])
        ps.errorbar(at, XPOS[c] + dx, m, lo, hi, col, mk)
    c0 = 100 * CI[(csvname, 'C0')][0]
    at.plot([1.85, 7.0], [c0, c0], color=col, ls=(0, (1, 1.5)), lw=0.8, zorder=1)
at.axvline(1.75, color=ps.LIGHT, lw=0.6, zorder=0)
ab.axvline(1.75, color=ps.LIGHT, lw=0.6, zorder=0)
at.set_ylim(-0.5, 20)
at.set_yticks([0, 5, 10, 15])
at.set_ylabel('pairs reversed (%)')
at.tick_params(axis='x', labelbottom=False, length=0)
at.text(0.0, 1.04, 'Controlled reversals', transform=at.transAxes, ha='left', va='bottom', fontsize=ps.PANEL_SIZE, color=ps.INK)
hl = [Line2D([], [], marker=ps.MODEL_MARKERS[n], ls='', color=ps.MODEL_COLORS[n], ms=4.2, label=n) for n, *_ in MODELS]
hl.append(Line2D([], [], color=ps.MID, ls=(0, (1, 1.5)), lw=0.8, label='C0 rate'))
at.legend(handles=hl, loc='upper left', ncol=3, handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.0, 1.0))
ab.axhline(0, color=ps.INK, lw=0.6, zorder=1)
stars = []
for name, csvname, tag, dx in MODELS:
    col, mk = ps.MODEL_COLORS[name], ps.MODEL_MARKERS[name]
    for c in CONDS[2:]:
        r = v4[(v4.panel == 'a') & (v4.model == csvname) & (v4.cond == c)].iloc[0]
        ps.errorbar(ab, XPOS[c] + dx, 100 * r.excess, 100 * r.excess_lo, 100 * r.excess_hi, col, mk, ms=3.6)
        if bool(r.sig_bonferroni):
            ab.text(XPOS[c] + dx, 100 * r.excess_hi + 0.3, '*', ha='center', va='bottom', fontsize=8, color=ps.INK)
            stars.append(f'{csvname} {c}')
ab.set_ylim(-3, 9)
ab.set_yticks([0, 4, 8])
ab.set_ylabel('difference\nfrom C0\n(paired, pp)', linespacing=1.0)
ab.set_xlim(-0.6, 7.0)
ab.set_xticks([XPOS[c] for c in CONDS], [TICK[c] for c in CONDS])
fig.align_ylabels([at, ab])
mac = figcheck.macros()
assert stars == ['RankZephyr C2', 'RankZephyr C3', 'RankZephyr C5'], stars
labels = []
for name, csvname, tag, _ in MODELS:
    mm = 'RZ' if tag == 'zephyr' else 'FIRST'
    for c, w in (('R', 'R'), ('C0', 'Czero')):
        labels.append((f'{100 * CI[(csvname, c)][0]:.1f}', f'ctrl{mm}{w}'))
    for c, w in zip(CONDS[2:], ('Cone', 'Ctwo', 'Cthree', 'Cfour', 'Cfive')):
        r = v4[(v4.panel == 'a') & (v4.model == csvname) & (v4.cond == c)].iloc[0]
        labels.append((f'{100 * r.rate:.1f}', f'ctrl{mm}{w}'))
rep = figcheck.report('Fig3_controlled', fig, markers, labels, out=f'{OUT}.check.json')
fig.savefig(OUT.replace('.pdf', '.png'), dpi=300)
ps.save(fig, OUT)
print({k: v for k, v in rep.items() if k != 'label_check'}); print('label mismatches:', [x for x in rep.get('label_check', []) if not x[3]])
