# Compact RNA observations retain part of the late population change

In the MeRLin sustained-treatment study, two frozen static-atlas coordinates retained useful information from the observed day-57 RNA. They improved forecasts of the subsequent population change for each of the three rotated cut recipients. The endpoint was slightly worse than the matched population-template reference overall. A four-dimensional subspace learned from the early target observations approached the full-input direct predictor on both scores. The findings support a compact observation update for one schedule and one late interval. [Data source](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299589) · [Fixed design](COMPRESSION_PROTOCOL.md)

## State and controls

The test takes 179 genes from a held day-57 recipient, forms one state $z=U^\top(x_{57}-\mu_{0,x})$, and scores 128 different RNA genes. The shared autonomous generator is $\dot z=(\log q/36)z$, with $q$ estimated from the other recipients at days 0, 21, and 57. The readout is $\hat y=\mu_{0,y}+Bz$, with the decoder fit only on the six training samples. Saved states can resume the same transition for any duration. A one-shot direct exponential shrinkage with this fitted $q$ produces the same prediction at the held horizon. Six different recipients provide day-92 RNA and remain outside all fitting. The actual change is the late population mean minus the observed cut RNA, with no recipient pairing.

| Cut-state representation and transition | Day-92 endpoint RMSE | Day-57→92 change RMSE |
|---|---:|---:|
| Day-0 reference, zero change | 0.15991 | 0.16227 |
| Static atlas, 1 axis | 0.16367 | 0.16791 |
| Static atlas, 2 axes, hold observed state | 0.18058 | 0.16227 |
| Static atlas, 2 axes, skip individual cut | 0.15457 | 0.14955 |
| Static atlas, 2 axes, update and advance | 0.15529 | 0.12738 |
| Static atlas, 4 axes, update and advance | 0.15775 | 0.12362 |
| Static atlas, 8 axes, update and advance | 0.15571 | 0.12351 |
| Target-fitted PCA, 2 axes | 0.15584 | 0.12636 |
| Two training-stage displacement directions | 0.15545 | 0.12677 |
| Target-fitted PCA, 4 axes | 0.15434 | 0.11017 |
| Direct ridge, all 179 inputs, matched shrinkage | 0.15375 | 0.10846 |
| Privileged contraction with measured output genes at the cut | 0.15064 | 0.08738 |

The two-axis static update reduced change RMSE by 14.8% over the two-axis cut-skipping control. Averaging the nine reused early folds for each held day-57 recipient, the changes were 0.12853→0.10592, 0.10356→0.10237, and 0.19963→0.16424. The endpoint improved for one of the three recipients. The target-fitted rank-four model trailed the equal-information full model by 0.00171 on change RMSE, while the two-axis static model trailed its target-fitted rank-two counterpart by 0.00101. Target PCA was evaluated at ranks 1, 2, and 4 because six fitted rows cannot identify eight target axes. The registered rank-eight comparison was run only for the available static atlas. [Recorded scores](compression_scores.json) · [Recipient-level recomputation](compression_verification.json)

### Attribution to the cut and endpoint readouts

A post hoc cross of the two saved cut readouts and two predicted endpoints separates their contributions to the change score. For the static rank-two state, pairing the better-informed cut readout with the unchanged template endpoint already produces RMSE **0.12883**, close to the complete updated prediction **0.12738**. Pairing the template cut with the individually updated endpoint gives **0.16058**, worse than using the template for both (**0.14955**). Averaging the two orders in which the readouts are replaced assigns a **+0.00766** MSE reduction to the cut estimate and **−0.00152** to the endpoint estimate. The other two-dimensional projections and the full-input direct model show the same signs. The hybrids are score diagnostics assembled from fitted forecasts and do not constitute state trajectories. The mechanism preserves cut RNA information useful for estimating a change; these data supply little evidence that the retained individual update improves forecasting the future RNA itself. [Readout swaps](cut_attribution.json) · [Reproduction hashes](cut_attribution.sha256)

## Mechanism decision

Retain a low-dimensional observation update with a fitted scalar generator as a baseline. Keep the frozen atlas as an option for the sparse target-data setting. This comparison gives no observed advantage for atlas pretraining over a rank-matched temporal fit or for Flow over the equivalent direct shrinkage. All estimates concern one treated cohort with RNA harvested from different recipients at each age. Validation of an open-loop prediction, alternate action or other assay requires additional real data.

The independent verifier recomputed all 27 fold scores, confirmed panel disjointness and obtained a maximum saved-state resume deviation of $4.44\times10^{-16}$ using two 17.5-day steps in place of a single 35-day advance. Fitted arrays and gene-level predictions are on the authorized server in `/root/autodl-tmp/lcw_sustained_rna_flow_20261211/compression_result`. [Implementation and archive checksums](compression.sha256) · [Verifier checksums](compression_verification.sha256)
