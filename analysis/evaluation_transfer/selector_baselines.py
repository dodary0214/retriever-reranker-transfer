"""Reference choices for query-specific reranker selection on the gain-retention scale (manuscript Section 7.2,
Appendix D, Table D1, open markers of Fig. 4(b)).

CPU only, existing outputs only. Executes analyze.py's source up to '# ... run everything' (definitions and data
loading; writes no files) and reuses its nDCG@10 matrix, best-single rule (bs_index) and query bootstrap (BW, ci).

For every four-reranker set and every retriever pair (both directions pooled, as for the oracle gain retention),
the numerator of the gain retention replaces the transferred oracle choice r*_X(q) by:
  transferred_oracle       r*_X(q), the source retriever's label-informed per-query choice (reproduces Table 3 / Fig. 4)
  transferred_best_single  b_X, the source retriever's best single model by dataset mean, reused for every query
  consensus_rbo            the model whose top 10 has the highest mean RBO (p=0.9, depth 10) with the other three
                           models of the set (target outputs of the query only)
  nqc / gap                pointwise sets only: highest within-dataset, within-retriever percentile of the top-10
                           score standard deviation / of the first-minus-second score (target outputs of all queries)
  random_expect            expected value of a uniform choice among the four models
  trained_on_target_cv     gradient-boosted regression, one per set, of each member's relative nDCG@10 (nDCG@10
                           minus the query's mean over the set) on features of the set members' outputs under the
                           target retriever, trained under the target retriever on the other four of five query folds
  trained_on_source        the same model trained under the source retriever on the same folds, applied to the
                           target retriever's features of the held-out queries
  crossfit_best_single     the best single model of each dataset by mean nDCG@10 on the training queries of the
                           same folds under the target retriever, applied to the held-out queries (held-out
                           counterpart of the all-query reference b_Y)
Trained-selector features use only the outputs of the set's four models; percentile features are computed over
the unlabeled outputs of all evaluation queries of a dataset, held-out folds included. Denominator and reference model b_Y are unchanged. Bootstrap intervals resample queries (BW); trained-selector
predictions are fixed within the bootstrap. Ties in argmax go to the first model in ALL6 order.

Writes $RRT_OUT/derived/selector_baselines_sets.csv (per set and selector) and
$RRT_OUT/derived/selector_baselines_groups.csv (k-group means with 95% intervals, plus paired rows source_minus_target:
trained_on_source minus trained_on_target_cv, and target_minus_crossfit: trained_on_target_cv minus
crossfit_best_single).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from common import EXP, OUT as OUT_ROOT, REPO  # noqa: E402

AN = os.path.join(REPO, 'analysis', 'analyze.py')
OUT = os.path.join(OUT_ROOT, 'derived')
os.makedirs(OUT, exist_ok=True)
src = open(AN).read()
pre = src[:src.index('# ================================================================ run everything')]
g = {'__file__': AN, '__name__': 'analyze_prefix'}
exec(compile(pre, AN, 'exec'), g)
EVAL, ALL6, LW, NAME, RET = (g[x] for x in ('EVAL', 'ALL6', 'LW', 'NAME', 'RETRIEVERS'))
X, bs_index, BW, ci, read_lines, run_paths = (g[x] for x in ('X', 'bs_index', 'BW', 'ci', 'read_lines', 'run_paths'))
PW = [m for m in ALL6 if m not in LW]

keys = EVAL
n = len(keys)
ix = np.arange(n)
ds = np.array([k[0] for k in keys])
PAIRS = list(itertools.combinations(RET, 2))
Wb = BW(keys)
COMBOS = [list(c) for c in itertools.combinations(ALL6, 4)]
kidx = {k: i for i, k in enumerate(keys)}
midx = {m: j for j, m in enumerate(ALL6)}

# ---------------------------------------------------------------- outputs: top-10 lists, scores, first-stage scores
TOP, SC, FS, FSTOP, QTXT = {}, {}, {}, {}, {}
for d in dict.fromkeys(ds):
    want = {k[1] for k in keys if k[0] == d}
    qt = pd.read_csv(f'{EXP}/common/queries/{d}.tsv', sep='\t', header=None, names=['q', 't'], dtype=str, quoting=3)
    QTXT.update({(d, q): t for q, t in zip(qt.q, qt.t) if q in want})
    for r in RET:
        rows = [x for x in read_lines([f'{EXP}/common/runs/{d}.{r}.top100.txt']) if x[0] in want]
        df = pd.DataFrame(rows, columns=['q', 'doc', 'rank', 'score']).sort_values(['q', 'rank'])
        for q, sub in df.groupby('q', sort=False):
            FS[(d, q, r)] = sub.score.values.astype(float)
            FSTOP[(d, q, r)] = list(sub.doc.values[:10])
        for m in ALL6:
            rows = [x for x in read_lines(run_paths(d, r, m)) if x[0] in want]
            df = pd.DataFrame(rows, columns=['q', 'doc', 'rank', 'score']).sort_values(['q', 'rank'])
            for q, sub in df.groupby('q', sort=False):
                TOP[(d, q, r, m)] = list(sub.doc.values[:10])
                SC[(d, q, r, m)] = sub.score.values[:10].astype(float)
assert len(QTXT) == n
assert all((d, q, r, m) in TOP for d, q in keys for r in RET for m in ALL6)

P_RBO = 0.9


def rbo10(a, b):
    """truncated RBO at depth 10; a list shorter than 10 stops growing"""
    s, sa, sb = 0.0, set(), set()
    for i in range(10):
        if i < len(a):
            sa.add(a[i])
        if i < len(b):
            sb.add(b[i])
        s += P_RBO ** i * len(sa & sb) / (i + 1)
    return (1 - P_RBO) * s


RB = {}
for d, q in keys:
    for r in RET:
        for m1, m2 in itertools.combinations(ALL6, 2):
            RB[(d, q, r, m1, m2)] = RB[(d, q, r, m2, m1)] = rbo10(TOP[(d, q, r, m1)], TOP[(d, q, r, m2)])

# ---------------------------------------------------------------- label-free score predictors (pointwise)
PRED = {}
for name, f in (('nqc', lambda s: np.std(s)), ('gap', lambda s: s[0] - s[1] if len(s) > 1 else 0.0)):
    for r in RET:
        for m in PW:
            v = pd.Series([f(SC[(d, q, r, m)]) for d, q in keys])
            PRED[(name, r, m)] = v.groupby(ds).rank(pct=True).to_numpy()

# ---------------------------------------------------------------- trained selectors (one per four-reranker set)
# features use only the outputs of the set's four models under one retriever
NDCG = {r: X('nDCG@10', keys, ALL6, r) for r in RET}
rows = []
for r in RET:
    for d, q in keys:
        fs = FS[(d, q, r)]
        f_std, f_wig = np.std(fs[:10]), fs[:10].mean() - fs.mean()
        f_gap = fs[0] - fs[1] if len(fs) > 1 else 0.0
        for m in ALL6:
            sc = SC[(d, q, r, m)]
            rows.append(dict(d=d, q=q, r=r, m=m, qlen=len(QTXT[(d, q)].split()), ncand=len(fs),
                             fs_std=f_std, fs_wig=f_wig, fs_gap=f_gap,
                             rbo_fs=rbo10(TOP[(d, q, r, m)], FSTOP[(d, q, r)]),
                             sc_std=np.std(sc) if m in PW else np.nan,
                             sc_gap=(sc[0] - sc[1] if len(sc) > 1 else 0.0) if m in PW else np.nan))
F0 = pd.DataFrame(rows)
for c in ['fs_std', 'fs_wig', 'fs_gap', 'sc_std', 'sc_gap']:
    F0[c] = F0.groupby(['d', 'r', 'm'] if c.startswith('sc') else ['d', 'r'])[c].rank(pct=True)
F0['qi'] = [kidx[(d, q)] for d, q in zip(F0.d, F0.q)]
F0 = pd.concat([F0, pd.get_dummies(F0.m, prefix='m', dtype=float), pd.get_dummies(F0.d, prefix='d', dtype=float)],
               axis=1)
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
           random_state=0)
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(n), ds, groups=ix))
TP = {}  # (set name, trained under a, applied to b) -> n x 4 predictions in set order
for c in COMBOS:
    nm = '+'.join(NAME[x] for x in c)
    cidx = [midx[m] for m in c]
    Fc = F0[F0.m.isin(c)].copy()
    Fc['cons'] = [np.mean([RB[(d, q, r, m, o)] for o in c if o != m]) for d, q, r, m in zip(Fc.d, Fc.q, Fc.r, Fc.m)]
    Fc['y'] = [NDCG[r][i, midx[m]] - NDCG[r][i, cidx].mean() for r, i, m in zip(Fc.r, Fc.qi, Fc.m)]
    feats = [x for x in Fc.columns if x not in ('d', 'q', 'r', 'm', 'y', 'qi') and not (x.startswith('m_') and
                                                                                     x[2:] not in c)]
    Fr = {r: Fc[Fc.r == r].sort_values(['qi', 'm']) for r in RET}
    for a in RET:
        for b in RET:
            TP[(nm, a, b)] = np.full((n, 4), np.nan)
    for tr, te in folds:
        trs, tes = set(tr), set(te)
        for a in RET:
            A = Fr[a][Fr[a].qi.isin(trs)]
            mdl = HistGradientBoostingRegressor(**HGB).fit(A[feats].values, A.y.values)
            for b in RET:
                B = Fr[b][Fr[b].qi.isin(tes)]
                for (qi, m), v in zip(zip(B.qi, B.m), mdl.predict(B[feats].values)):
                    TP[(nm, a, b)][qi, c.index(m)] = v
assert not any(np.isnan(v).any() for v in TP.values())


# ---------------------------------------------------------------- gain retention
def gain(c, choose):
    """choose(XX, BS, STAR, a, b) -> chosen column index (within c) per query under target b, source a"""
    XX = {r: X('nDCG@10', keys, c, r) for r in RET}
    BS, STAR = {}, {}
    for r in RET:
        BS[r], STAR[r] = bs_index(XX[r], ds)
    vals, boots, acc, mean_sel = [], [], [], []
    for p in PAIRS:
        num = den = 0
        for a, b in (p, p[::-1]):
            s = choose(XX, BS, STAR, a, b)
            num = num + XX[b][ix, s] - XX[b][ix, BS[b]]
            den = den + XX[b].max(1) - XX[b][ix, BS[b]]
            acc.append(np.mean(np.abs(XX[b][ix, s] - XX[b].max(1)) < 1e-9))
            mean_sel.append(XX[b][ix, s].mean())
        vals.append(num.sum() / den.sum())
        boots.append((Wb @ num) / (Wb @ den))
    return float(np.mean(vals)), np.nanmean(np.vstack(boots), 0), float(np.mean(acc)), float(np.mean(mean_sel))


def random_expect(c):
    XX = {r: X('nDCG@10', keys, c, r) for r in RET}
    BS = {r: bs_index(XX[r], ds)[0] for r in RET}
    vals, boots = [], []
    for p in PAIRS:
        num = sum(XX[b].mean(1) - XX[b][ix, BS[b]] for b in p)
        den = sum(XX[b].max(1) - XX[b][ix, BS[b]] for b in p)
        vals.append(num.sum() / den.sum())
        boots.append((Wb @ num) / (Wb @ den))
    return float(np.mean(vals)), np.nanmean(np.vstack(boots), 0), np.nan, float(np.mean([XX[b].mean() for b in RET]))


def consensus(c, r):
    M = np.array([[np.mean([RB[(d, q, r, m, o)] for o in c if o != m]) for m in c] for d, q in keys])
    return M.argmax(1)


def by_pred(name, c, r):
    return np.column_stack([PRED[(name, r, m)] for m in c]).argmax(1)


CF = {}


def crossfit_best_single(XX, b):
    """per query: best single model of its dataset under b, selected on the training queries of its fold"""
    if b not in CF:
        s = np.zeros(n, dtype=int)
        for tr, te in folds:
            for d in dict.fromkeys(ds):
                s[te[ds[te] == d]] = int(np.argmax(XX[b][tr[ds[tr] == d]].mean(0)))
        CF[b] = s
    return CF[b]


def by_trained(a, b, c):
    return TP[('+'.join(NAME[x] for x in c), a, b)].argmax(1)


rows, BOOT = [], {}
for c in COMBOS:
    k = sum(x in LW for x in c)
    nm = '+'.join(NAME[x] for x in c)
    sel = {'transferred_oracle': lambda XX, BS, STAR, a, b: STAR[a],
           'transferred_best_single': lambda XX, BS, STAR, a, b: BS[a],
           'consensus_rbo': lambda XX, BS, STAR, a, b: consensus(c, b)}
    if k == 0:
        sel['nqc'] = lambda XX, BS, STAR, a, b: by_pred('nqc', c, b)
        sel['gap'] = lambda XX, BS, STAR, a, b: by_pred('gap', c, b)
    sel['trained_on_target_cv'] = lambda XX, BS, STAR, a, b: by_trained(b, b, c)
    sel['trained_on_source'] = lambda XX, BS, STAR, a, b: by_trained(a, b, c)
    CF.clear()
    sel['crossfit_best_single'] = lambda XX, BS, STAR, a, b: crossfit_best_single(XX, b)
    for sname, f in sel.items():
        v, bt, acc, mn = gain(c, f)
        rows.append(dict(set=nm, k=k, selector=sname, G=v, acc=acc, mean_ndcg=mn))
        BOOT[(nm, sname)] = bt
    v, bt, acc, mn = random_expect(c)
    rows.append(dict(set=nm, k=k, selector='random_expect', G=v, acc=acc, mean_ndcg=mn))
    BOOT[(nm, 'random_expect')] = bt
S = pd.DataFrame(rows)
S.to_csv(f'{OUT}/selector_baselines_sets.csv', index=False)

grp = []
for (k, s), z in S.groupby(['k', 'selector'], sort=True):
    b = np.nanmean(np.vstack([BOOT[(nm, s)] for nm in z.set]), 0)
    lo, hi = ci(b)
    grp.append(dict(k=k, selector=s, n_sets=len(z), G=z.G.mean(), lo=lo, hi=hi, acc=z.acc.mean(),
                    mean_ndcg=z.mean_ndcg.mean()))
for k in (0, 1, 2):
    mem = S[S.k == k].set.unique()
    b = np.nanmean(np.vstack([BOOT[(nm, 'trained_on_source')] - BOOT[(nm, 'trained_on_target_cv')] for nm in mem]), 0)
    lo, hi = ci(b)
    diff = (S[(S.k == k) & (S.selector == 'trained_on_source')].G.mean()
            - S[(S.k == k) & (S.selector == 'trained_on_target_cv')].G.mean())
    grp.append(dict(k=k, selector='source_minus_target', n_sets=len(mem), G=diff, lo=lo, hi=hi, acc=np.nan,
                    mean_ndcg=np.nan))
    b = np.nanmean(np.vstack([BOOT[(nm, 'trained_on_target_cv')] - BOOT[(nm, 'crossfit_best_single')]
                              for nm in mem]), 0)
    lo, hi = ci(b)
    diff = (S[(S.k == k) & (S.selector == 'trained_on_target_cv')].G.mean()
            - S[(S.k == k) & (S.selector == 'crossfit_best_single')].G.mean())
    grp.append(dict(k=k, selector='target_minus_crossfit', n_sets=len(mem), G=diff, lo=lo, hi=hi, acc=np.nan,
                    mean_ndcg=np.nan))
G = pd.DataFrame(grp).sort_values(['k', 'selector']).reset_index(drop=True)
G.to_csv(f'{OUT}/selector_baselines_groups.csv', index=False)
pd.set_option('display.width', 200)
print(G.round(3).to_string(index=False))
