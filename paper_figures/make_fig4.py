"""Fig. 4: agreement of pairwise significance conclusions (a) and gain retention of choices reused from the source
retriever (b): label-informed per-query choices (filled) and the best single reranker (open).
Inputs: $PAPER_FIG_SRC/derived/ksets_table3_groups.csv and derived/selector_baselines_groups.csv
(analysis/evaluation_transfer/selector_baselines.py).
Output: $RRT_OUT/paper_figures/Fig4.pdf (372 TeX pt x 52 mm), included at \\textwidth."""
import os
import sys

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
OUT = os.path.join(FIGDIR, 'Fig4.pdf')

t = pd.read_csv(f'{SRC}/derived/ksets_table3_groups.csv').set_index('k')
data = {'sig': [tuple(t.loc[k, c] for c in ('sig', 'sig_lo', 'sig_hi')) for k in (0, 1, 2)],
        'ret': [tuple(t.loc[k, c] for c in ('retention', 'retention_lo', 'retention_hi')) for k in (0, 1, 2)]}
xt = [f'k = {k}\n({int(t.loc[k, "n_sets"])} set{"s" if t.loc[k, "n_sets"] > 1 else ""})' for k in (0, 1, 2)]

ps.setup()
fig, axes = ps.figure('full', height_mm=52, ncols=2, wspace=0.42)
markers = []
for ax, key, lab, letter, title in [(axes[0], 'sig', 'agreement of\nconclusions', 'a', 'Aggregate evaluation'),
                                    (axes[1], 'ret', 'oracle gain retained', 'b', 'Query-specific choice')]:
    for k, (m, lo, hi) in enumerate(data[key]):
        ps.errorbar(ax, k, m, lo, hi, ps.K_COLORS[k], ps.K_MARKERS[k])
        ax.annotate(f'{m:.3f}', (k, m), xytext=(6, 0), textcoords='offset points', va='center', fontsize=ps.FONT_SIZE, color=ps.MID)
    ax.set_xticks(range(3))
    ax.set_xticklabels(xt)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(lab, linespacing=1.0)
    ps.panel_label(ax, letter, title=title)
gt = pd.read_csv(f'{SRC}/derived/selector_baselines_groups.csv')
gt = gt[gt.selector == 'transferred_best_single'].set_index('k')
for k in (0, 1, 2):
    ps.errorbar(axes[1], k, gt.loc[k, 'G'], gt.loc[k, 'lo'], gt.loc[k, 'hi'], ps.K_COLORS[k], ps.K_MARKERS[k], filled=False)
axes[1].set_ylim(-0.12, 1.05)
axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ps.ref_line(axes[1], 1.0, None)
ps.ref_line(axes[1], 0.0, None)
for y, txt in ((1.0, 'target\noracle'), (0.0, 'best single\nreranker')):
    axes[1].text(1.03, y, txt, transform=axes[1].get_yaxis_transform(), ha='left', va='center',
                 fontsize=ps.FONT_SIZE, color=ps.MID, linespacing=1.0, clip_on=False)
hk = [Line2D([], [], marker='o', ls='', color=ps.INK, ms=4.2, label='per-query choice'),
      Line2D([], [], marker='o', ls='', color=ps.INK, mfc='white', ms=4.2, label='single best model')]
axes[1].legend(handles=hk, loc='center', bbox_to_anchor=(0.5, 0.27), handlelength=1.0, borderaxespad=0.2)
fig.text(0.5, 0.01, 'number of listwise rerankers in a four-model set', ha="center", va="bottom", fontsize=ps.LABEL_SIZE)
fig.subplots_adjust(left=0.10, right=0.86, top=0.9, bottom=0.25)

fig.canvas.draw()
rad = 4.2 / 2 * fig.dpi / 72
for ax, key in ((axes[0], 'sig'), (axes[1], 'ret')):
    for k, (m, lo, hi) in enumerate(data[key]):
        x, y = ax.transData.transform((k, m))
        markers.append((f'{key} k={k}', x, y, rad))
W = ('Kzero', 'Kone', 'Ktwo')
labels = [(f'{data["sig"][k][0]:.3f}', f'sig{W[k]}') for k in range(3)] + \
         [(f'{data["ret"][k][0]:.3f}', f'ret{W[k]}') for k in range(3)] + \
         [(f'[{data["sig"][k][1]:.3f}, {data["sig"][k][2]:.3f}]', f'sig{W[k]}CI') for k in range(3)] + \
         [(f'[{data["ret"][k][1]:.3f}, {data["ret"][k][2]:.3f}]', f'ret{W[k]}CI') for k in range(3)]
fig.savefig(OUT.replace('.pdf', '.png'), dpi=300)
rep = figcheck.report('Fig4', fig, markers, labels, out=OUT + '.check.json')
ps.save(fig, OUT)
print({k: v for k, v in rep.items() if k != 'label_check'})
print('label mismatches:', [x for x in rep.get('label_check', []) if not x[3]])
