# Which history effects survive a change in the subsequent action?

**2026-12-11.** In two sets of WM989 colony experiments, changing the initial inhibitor exposure changed the future high-versus-low dose response in the same direction. Transferring the size of that interaction across inhibitors was worse than predicting zero interaction. The shared-gain FISH model failed to improve with real midpoint observations. On broad RNA outputs, the tested low-rank shared Flow was also worse than zero interaction in each held prefix block. The paired functional contrasts justify distinguishing the prefixes for those measured branches. The tests exclude the current gain and three-axis models as general defaults. [Original experiments and source tables](https://www.nature.com/articles/s41467-026-70862-w) · [Mathematical scope](CLOSURE.md)

## Functional transfer across inhibitor histories

Figure 2g contains three JNK-IN-8 experiments with all four combinations of two low-dose prefix histories and two subsequent trametinib doses. Supplementary Figure 3g contains the same grid for two T5224 experiments with distinct experiment IDs. The functional outcome is the colony count at the end of the second interval. The first and second intervals were each 14 days. Data from Figure 2b were not treated as additional replicates because it reuses experiments from these panels. [Frozen comparison](COLONY_PROTOCOL.md) · [Original Figure 2](https://www.nature.com/articles/s41467-026-70862-w/figures/2)

The three JNK-IN-8 log-count double differences were −0.933, −1.273 and −0.604. The two T5224 differences were −0.318 and −0.339. The source mean of −0.937 predicted the direction in both T5224 experiments. It systematically overestimated the magnitude, with RMSE **0.608** versus **0.329** for zero interaction and **1.265** with swapped labels. On raw counts the corresponding errors were **16.03**, **12.04** and **40.01** colonies. A direct interaction regression has the same estimate as the shared one-coordinate integrator at this single duration. Retain the direction result in these five experiments and reject an invariant amplitude across the two inhibitor histories. A distinct intervention in the same line widens protocol coverage and does not provide cross-line or cross-study validation. [Per-experiment contrasts and errors](colonies_scores.json)

## Real midpoint observation at a fixed time

The workbook uses 16 dataset labels for six unique physical sets. Raw cell observations and geometric signatures agree across all duplicate sets. Keep the final complete block of six and split by entire culture. The same-trametinib history difference on three selected genes has RMSE **0.02738** from the training mean, **0.02907** from the shared observation gain, and **0.02573** from matched-budget ridge with the same measured input. The shared model's improvement against the mean is negative. Its exact whole-culture swap probability is **595/720**. The descriptive replay for the ridge on that primary target gives **89/720**. Retire the tested positive scalar update as the default on this panel. The six cultures are independent within the study. Cells are destructive measurements and the three genes were selected by the original authors. [FISH design and results](FISH_RESULTS.md) · [Audit and fit verification](fish_verification.json) · [Held-culture scores](fish_scores.json)

The same six cultures also support a held-culture test of whether within-cell RNA coexpression adds predictive information beyond each channel’s marginal frequency. For the two observed suffixes after dexamethasone, the marginal shared model reduced co-exceedance difference RMSE from 0.15527 to 0.13510. Adding excess coexpression raised it to 0.14438. The primary outcome was repeatable across disjoint cell halves, while the added midpoint coordinate had a negative cross-half estimate at 25 cells per well. [Joint-readout results and destructive controls](FISH_JOINT_RESULTS.md)

## Broad RNA scores on held history and suffix combinations

The official GSE311827 archive contains 192 bulk RNA samples. Four prefix chemicals each have two history arms and four common observed suffixes. The design flags Sample_141 and Sample_147 as `indexjumped=yes`. The remaining 94 common-suffix samples were used. Each of 24 folds holds both history arms for two suffixes of one prefix and derives a single reusable state from the other two training suffixes and the other blocks. The genes retained using only training data range from 11,974 to 12,055 per fold, excluding the three FISH genes. This is retrospective combination transfer at a fixed sampling time. Passage keys linking the different arms are unavailable. The 24 folds and the four prefix blocks belong to the same study and do not count as separate biological replications. [Frozen protocol](BULK_PROTOCOL.md) · [GEO study and sample design](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311827) · [Author metadata](https://github.com/arjunrajlaboratory/cellularmemory/blob/ed565d810bd1aa0b067c761c13bfb98989240417/extractedData/burninrnaseq/202208/studydesign.tsv)

| Model | History contrast RMSE | History-by-suffix double-difference RMSE |
|---|---:|---:|
| Zero history difference | **0.5211** | **0.6378** |
| Known-suffix mean for the same prefix | 0.5522 | **0.6378** |
| Full-gene additive direct | 0.6329 | 0.7325 |
| Same-rank signed direct | 0.6510 | 0.8325 |
| Positive-gain shared Flow | 0.7318 | 0.8301 |
| Shared Flow with another prefix's saved state | 0.6579 | 0.7262 |

The saved state was replayed as two half intervals with maximum absolute discrepancy of **8.88×10⁻¹⁶**. Both intervals use the same action. This verifies model composition and leaves the unobserved times unevaluated. The held double difference was worse than zero in each of the four prefix blocks and worse than the block-state swap in every block. A post-readout diagnostic projects the actual held contrasts onto the training-only three-dimensional subspace. **75.4%** of the observed double-difference squared magnitude lies outside that space. Even inside the space the prediction error is **0.3822 MSE**, compared with **0.1000** for zero projected double difference. The current construction thus has both a restricted readout span and poor transfer of coordinates it can express. This bound includes assay and condition-mean estimation noise. It does not establish that the component outside the span is predictable from a richer history. [Per-block and per-fold results](bulk_scores.json) · [Replayed state and error decomposition](bulk_decomposition.json)

**Decision.** Drop the current three-axis positive-separable representation–transition pair as the default. Its signed control also misses the observed branch magnitudes. Test whether measured, matched early population states improve future contrasts before enlarging the state or adding action feedback. The comparison of fixed and state-dependent generators requires more than one held duration, and an order-sensitive model needs explicitly observed order contrasts. [Identifiability and candidate loss](CLOSURE.md)

## Connection to the existing transition mechanism

The local `LatentWorld.initial_state` and `LatentWorld.rollout` expose the corresponding state-reuse path, with actions and physical durations entering `step`. The RNA endpoint generator is a separate call path and does not establish repeated state dynamics. The remote `research` head was `6566b0d1354987acabc501d3c0217d07e7effcf7` when inspected. Its ordered-probability Flow is the nearest current project baseline. In a three-donor held branch experiment, it reduced double-difference RMSE to 0.14067 from 0.15491. Same-input direct prediction and zero interaction gave 0.13735 and 0.13555. A tenfold shrinkage setting reached 0.13412 on the same cohort as a sensitivity analysis. The extra contrast objective hurt at the main shrinkage setting. Compare future variants against the direct and zero baselines before changing production. [Production transition interface](../../../src/world/model.py) · [Pinned GitHub evidence](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-11-action-conditioned-distribution-flow/REPORT.md)

## Reproduction

The full raw assay data, predictions and fit files are stored in `/root/autodl-tmp/lcw_ap1_branch_memory_20261211/` on the authorized server. Local files are research reports, code, compact metrics and receipts. Source tables are publisher ZIP members verified for CRC integrity. The selected publisher workbooks and design table have [SHA-256 receipts](member_receipt.sha256) and [supplement receipts](supplement_receipt.sha256). Reproduce the colony and FISH scores with the downloaded publisher workbooks and the paths below.

```bash
cd /root/autodl-tmp/lcw_ap1_branch_memory_20261211
export PYTHONPATH=/root/autodl-tmp/lcw_functional_branch30_20261203/deps
export OPENBLAS_NUM_THREADS=1
PY=/root/miniconda3/bin/python
$PY -B colonies.py sources colonies_scores.json
$PY -B audit_fish.py sources/main_source.xlsx fish_workbook_audit.json
$PY -B fish_midpoint.py sources/main_source.xlsx fish_workbook_audit.json fish
$PY -B fish_direct_swaps.py fish/fish_forecasts.npz fish/fish_direct_swaps.json
$PY -B bulk_flow.py bulk/GSE311827_log2CPM.txt.gz sources/studydesign.tsv bulk_flow_results
$PY -B verify_bulk.py bulk_flow_results
```

The bulk download and train inputs have [source sizes and hashes](bulk_manifest.json) and [run hashes](bulk_input.sha256). The full archive on the server includes the 24 held-fold predictions, gene lists, axes and gain tensors. The NCBI PMC copy of the publisher ZIP independently reproduces both workbook SHA-256 digests.
