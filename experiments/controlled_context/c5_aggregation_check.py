"""C5 excess over C0 under two aggregation rules and two numbers of permutations (manuscript Section 6.2, Appendix C).

The reported C5 rate (analyze.py --c5-perms 3) orders the target pair by its mean rank over the first three
permutations of each C1 list, whereas R and C0-C4 score every call. This check recomputes the C5 excess over C0
  meanrank  mean rank over the permutations of a C1 list, one reversal value (0, 0.5, 1) per list  (reported rule)
  percall   one reversal value per call, as for C0
with the first three or all five permutations. Rates are pair means pooled over pairs; intervals are two-sided 99%
percentile intervals (the Bonferroni level of the five C1-C5 comparisons) from 10,000 query resamples (seed 0).

in:  $RRT_CONTROLLED_DATA/controlled/{conditions.jsonl, pairs.tsv, rank_out.jsonl, models/rank_out_first.jsonl}
out: <outdir>/c5_aggregation_check.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))
from config import EXP, SEED  # noqa: E402

P1 = EXP / "controlled"
N_BOOT = 10000
MODELS = {"RankZephyr-7B": P1 / "rank_out.jsonl", "FIRST-7B": P1 / "models" / "rank_out_first.jsonl"}


def load(rank_file, cond, pairs):
    out = pd.read_json(rank_file, lines=True, dtype={"ranking": object})
    df = cond.merge(pairs, on=["qid", "pair_id"]).merge(out, on="call_id", how="inner")
    df["rankA"] = [r.index(a) + 1 for r, a in zip(df.ranking, df.docA)]
    df["rankB"] = [r.index(b) + 1 for r, b in zip(df.ranking, df.docB)]
    return df


def units(df, rule, n_perm):
    base = df[df.cond == "B"].set_index(["qid", "pair_id"])
    pref0 = (base.rankA < base.rankB).rename("pref0")
    c0 = df[df.cond == "C0"].copy()
    c0["a_above"] = (c0.rankA < c0.rankB).astype(float)
    c5 = df[(df.cond == "C5") & (df.perm < n_perm)].copy()
    if rule == "meanrank":
        c5 = c5.groupby(["qid", "pair_id", "cond", "rep"], as_index=False).agg(rankA=("rankA", "mean"),
                                                                               rankB=("rankB", "mean"))
        c5["a_above"] = np.where(c5.rankA < c5.rankB, 1.0, np.where(c5.rankA > c5.rankB, 0.0, 0.5))
    else:
        c5["a_above"] = (c5.rankA < c5.rankB).astype(float)
    u = pd.concat([c0[["qid", "pair_id", "cond", "a_above"]], c5[["qid", "pair_id", "cond", "a_above"]]],
                  ignore_index=True).join(pref0, on=["qid", "pair_id"])
    u = u[u.pref0.notna()]
    u["rev"] = np.where(u.a_above == 0.5, 0.5, (u.a_above == 1.0) != u.pref0.astype(bool)).astype(float)
    return u


def excess(u):
    pair = u.groupby(["qid", "pair_id", "cond"]).rev.mean().reset_index()
    q = sorted(pair.qid.unique())
    s = pair.pivot_table(index="qid", columns="cond", values="rev", aggfunc="sum").reindex(q).fillna(0)
    n = pair.pivot_table(index="qid", columns="cond", values="rev", aggfunc="count").reindex(q).fillna(0)
    idx = np.random.default_rng(SEED).integers(0, len(q), size=(N_BOOT, len(q)))
    rate = s.values[idx].sum(1) / n.values[idx].sum(1)
    cols = list(s.columns)
    ex = rate[:, cols.index("C5")] - rate[:, cols.index("C0")]
    point = s.sum() / n.sum()
    return point["C0"], point["C5"], np.percentile(ex, [0.5, 99.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(P1 / "results"))
    args = ap.parse_args()
    cond = pd.read_json(P1 / "conditions.jsonl", lines=True)
    pairs = pd.read_csv(P1 / "pairs.tsv", sep="\t", dtype={"docA": str, "docB": str})
    rows = []
    for model, f in MODELS.items():
        df = load(f, cond, pairs)
        for rule, n_perm in (("meanrank", 3), ("percall", 3), ("percall", 5), ("meanrank", 5)):
            c0, c5, (lo, hi) = excess(units(df, rule, n_perm))
            rows.append(dict(model=model, rule=rule, permutations=n_perm, C0=c0, C5=c5, excess=c5 - c0,
                             ci99_lo=lo, ci99_hi=hi, supported=bool(lo > 0)))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "c5_aggregation_check.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
