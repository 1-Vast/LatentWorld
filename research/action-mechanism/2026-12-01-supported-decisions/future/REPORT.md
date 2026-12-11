# R8 forecasting future population states

A direct RNA kernel Ridge reader beat persistence on all four prespecified held-out Waddington-OT time forecasts, with RMSE reductions of 18–47%. A post-exposure time-only reader also beat persistence on all four forecasts. RNA led at the half-day horizon and time alone led at one day. Swapping the contemporaneous C1 and C2 RNA sources improved three of four forecasts. The evidence concerns stage-related population expression prediction within one study. [Iteration and exposure record](iterations.md)

## Sequential development results

| Round | Comparison | Outcome and decision |
|---|---|---|
| 1 | Known target phase, held-out population. Direct and source-residual RNA readers share inputs and training labels. | Cuomo complete-history test, 62 training and 18 test populations in three components, benefited from residual KRR (0.24493 vs 0.25145 mean shift, 0.31554 direct KRR). In Jerber after shared HipSci codes were excluded, direct KRR/Ridge won in the two directions at 0.08630/0.16112 against mean shift at 0.11028/0.18455. The small training direction has only three records. Keep direct and residual readers as separate baselines. [Receipt](round-1.json) |
| 2 | Strict time tail. Estimate scalar, diagonal and kernel offset corrections at a fixed reference, or add a projected phase drift. | Cuomo scalar 0.33652 vs 0.34479 persistence. Diagonal 0.33969 and KRR 0.33989 did worse than scalar. In Jerber the best difference vs persistence was 0.00023 in one direction, and the other direction favored persistence. Adding latest-phase drift worsened all three folds. [Receipt](round-2.json) |
| 3 | Demand agreement between the last two observed reference increments before extrapolating. | The direction gate and scalar saturation give zero drift in Cuomo. Both gates are unavailable in Jerber, which exposes one historical increment. The feasible policy returned persistence there. A positive gate still needs a separate test. [Receipt](round-3.json) |
| 4 | Add a matched history or prior-to-current rate kernel at known phases. Compare a current-only reader and within-component derangements. | Cuomo residual KRR 0.24187 vs 0.24493 current only, with the matched rate beating the derangement median in two of three components. Small Jerber direct KRR 0.08374 vs 0.08630 current only, with the matched rate inside the derangement interval. Large Jerber 0.17345 vs 0.17423 current only, while direct RNA Ridge achieved 0.16112. The small Jerber component has only two complete derangements, although the resampling loop draws 128 times. Full-population means give these methods different cell budgets. The existing equal-budget Cuomo check favored two independent current aliquots pooled (0.27676) over matched history (0.29517). [Receipt](round-4.json) · [Prior equal-budget Cuomo evaluation](../../../historical-versions/v4/r3_remote_20261201/temporal/REPORT.md) |
| 5 | Prespecified Waddington-OT test, with RNA KRR, persistence and reference extrapolation on new assay dates. | Direct RNA KRR beat both persistence and source-residual KRR on every series and horizon. Pooled 512-cell current persistence beat a 256-current plus 256-history linear slope forecast across all four targets. The positive cosine gate reduced extrapolation error relative to the unattenuated linear slope, and persistence beat both. [Receipt](round-5.json) |
| 6 | Explore whether the Waddington reader's gain depends on its own series' state. | All four matched forecasts beat the no-query mean and the nearest training endpoint. The same reader improved three of four scores when C1 and C2 samples were swapped at the same time point. Series-specific forecasting advantages remain unresolved. [Receipt](round-6.json) |
| 7 | Compare RNA KRR with a clock-only KRR on identical training pairs and expression targets. | Time alone beats persistence in all four cases. RNA wins on the two half-day forecasts and the clock wins on the two one-day forecasts. The comparison was added after the reserved forecasts were scored. [Receipt](round-7.json) |

## Waddington-OT series and time forecast

The assay is the Dox series in GSE115943. The original raw sample files labeled C1 and C2 were read directly from the local GEO TAR archive. Only C1 Day 0–6 expression selected genes or supplied training transition labels. Two horizons were scored separately from Day 6 on Days 6.5 and 7. The ordinary endpoint training pairs are restricted to the same earlier period and matched nominal horizon. We chose the 256 most frequently detected gene IDs in the eligible training samples, normalized full cell libraries to CP10k, and used mean log1p expression. The two test series belong to one experimental study, and the eight scores per cell budget reflect sampling variation within assays. The found results are descriptive across two series and two correlated horizons. [GEO GSE115943](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115943)

| Forecast | Pooled Day 6 persistence | Pooled direct KRR | Pooled residual KRR | Current + matched earlier slope | Gated phase slope | Training output mean | Source-swapped KRR | Time-only KRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 Day 6.5 | 0.38425 | 0.26823 | 0.44203 | 0.58099 | 0.46932 | 0.28657 | 0.26560 | 0.28571 |
| C1 Day 7 | 0.27200 | 0.22319 | 0.34146 | 0.76962 | 0.49528 | 0.23938 | 0.22939 | 0.18988 |
| C2 Day 6.5 | 0.37515 | 0.19976 | 0.39710 | 0.61540 | 0.42683 | 0.22341 | 0.19573 | 0.22360 |
| C2 Day 7 | 0.33147 | 0.20696 | 0.35155 | 0.89537 | 0.48019 | 0.22021 | 0.20096 | 0.17419 |

Day 6.5/7 replacement by `1e8` after raw assay aggregation leaves all predictions unchanged. The same check replaced all future targets in the Cuomo and Jerber strict-tail folds and test-only target labels in the known-phase folds. All seven rounds were rerun with exact numerical agreement. Rounds 6 and 7 matched the Round 5 direct KRR seed by seed and independent scoring reproduced the reported sampling means. The receipts include input hashes, code hashes, per-component scores or raw sample-member identities, and per-seed Waddington scores. [Ledger](iterations.md)

```powershell
$env:OPENBLAS_NUM_THREADS='1'
1..4 | ForEach-Object { python -B run.py $_ }
python -B waddington.py
python -B waddington.py --source-controls
python -B waddington.py --clock-control
```
