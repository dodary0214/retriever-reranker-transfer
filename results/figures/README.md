# Figures

Plots of the results in `results/summary/`, as PDF (vector, Liberation Sans embedded) and PNG (600 dpi, rendered from
the PDF). Every plotted value is in the CSV files listed below. The PDFs are at their final print size (372 pt wide;
`reversal_rate_vs_top1_change` 260 pt) and all text is at least 8 pt at that size (tick labels 8 pt, axis titles and
legends 8.5 pt, panel labels 9 pt).

These overview plots are not drawn by a script in this repository. The figures as they appear in the article (Figs. 2,
3, 4 and 6) are drawn by `paper_figures/make_fig{2,3,4,B1}.py` from the same values; see `docs/reproduction.md`. The
article splits the overview `controlled_context_reversals` into Fig. 3 (panel a) and Fig. 6 (panel b), and its Fig. 4
adds the reused best single reranker from `summary/derived/selector_baselines_groups.csv`.

| File | Article | Content | Values |
|---|---|---|---|
| `candidate_overlap_and_agreement` | Fig. 2 | (a) top-100 Jaccard similarity and share of queries with an identical retrieved relevant set per retriever pair; (b) Cohen's κ of the per-query top-1 reranker between retrievers on relevant-set-identical units, per four-reranker set and k group, with the same-input rerun reference | `summary/figures/fig2_values.csv` (a), `summary/derived/ksets_sets.csv`, `ksets_groups.csv` (b) |
| `controlled_context_reversals` | Fig. 3 (a), Fig. 6 (b) | Experiment 2: (a) controlled reversal rate per condition (R, C0–C5) and paired difference from C0 with Bonferroni marks; (b) C1 reversal rate by correctness of the base call | `summary/figures/fig4_values.csv` |
| `evaluation_transfer` | Fig. 4 | agreement of significance conclusions and oracle gain retention between retrievers, by k group | `summary/derived/ksets_table3_groups.csv` |
| `reversal_rate_vs_top1_change` | Fig. 5 | share of relevant-set-identical units whose top-1 reranker changes, by the mean shared relevant–non-relevant reversal rate of the two listwise rerankers, by k group (share, 0–1) | `summary/derived/ksets_fig5_groups.csv` |

k = number of listwise rerankers in a four-reranker set (k = 0 blue circles, k = 1 purple squares, k = 2 vermillion
diamonds). Error bars are 95% query-bootstrap intervals (10,000 resamples, seed 0).
