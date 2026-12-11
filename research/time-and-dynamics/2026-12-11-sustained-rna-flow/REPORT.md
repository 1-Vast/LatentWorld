# Sustained-treatment RNA changes direction and benefits from a late population update

**In an independent WM4237-1 xenograft RNA study, two real later stages reversed the early expression direction under the same prescribed treatment. An actual-cut update combined with a late contraction calibration improved the held day-92 RNA state. At that horizon a direct contraction has exactly the same prediction.** Retain the observation-informed late update as a local candidate, with no claim of superiority for continuous integration or evidence about an action fork. [Original study](https://doi.org/10.1186/s12943-026-02622-9) · [GSE299589](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299589)

## Chronology and visible data

The official GEO titles and STAR count records match 15 distinct in-vivo recipient mice, 3 each on days 0, 21 and 57, and 6 on day 92. The 28,277 gene symbols share a unique human count axis. Harvest is destructive and each mouse appears at one RNA time. The publisher supplement confirms the design and provides barcode totals, without a matched barcode count matrix for this RNA comparison. One prescribed protocol, one tumor model and different recipients at each stage are available. Changes can reflect tumor composition, age, therapy or interactions among these factors. [Data admission and analysis](PROTOCOL.md) · [Publisher workbook receipt](../../multistep-intervention/2026-12-11-rna-barcode-state/merlin_workbook_coverage.json) · [Sample identities and numeric outputs](scores.json)

In nine early folds, select 2,048 genes from two day-0 and two day-21 recipients. The training early direction has cosine **0.894–0.988** with the corresponding held early difference, **−0.843 to −0.640** with the real day-21→57 change and **−0.689 to −0.540** with the real day-57→92 change. Against the mean of the day-57 group, each individual day-92 RNA vector gives negative alignment with the early direction in every fold. These folds reuse the same early and late recipients. The result tests a sustained progression hypothesis on this readout and does not identify an intracellular trajectory.

| Early-calibrated model | Day 57 open-loop endpoint RMSE | Day 92 open-loop endpoint RMSE | Day 92 updated endpoint RMSE |
|---|---:|---:|---:|
| Hold the state available at the forecast origin | **0.23682** | **0.18299** | **0.19272** |
| Direct continuation of early slope | 0.81366 | 1.48525 | 0.70111 |
| Shared autonomous affine, 14-day time constant | 0.33122 | 0.41743 | 0.39487 |
| Shared autonomous affine, 28-day time constant | 0.45231 | 0.59665 | 0.47972 |
| Shared autonomous affine, 56-day time constant | 0.58369 | 0.85586 | 0.56300 |

Each exponential is compatible with the same early means. The true-time model check verifies that a saved day-57 state reaches the same predicted day-92 state as one uninterrupted early-calibrated advance, to **1.78×10⁻¹⁵**. The real direction reversal defeats these particular early-calibrated laws even if their state is replaced with actual day-57 RNA. Adding an actual cut helps certain absolute forecasts and does not fix a frozen incorrect direction. [Protocol and individual held ages](scores.json)

## A late calibration using only information available by day 57

As a post-readout experiment, rotate one day-57 recipient as the updated state, and use the other two to estimate one attenuation factor from the observed early-axis projection. All day-92 measurements remain outside fitting. The comparison keeps the same actual observations for linear continuation, rank-one update and full-state contraction. The early baseline uses less input. Evaluations use the six day-92 recipients as a population with no pairing to the day-57 recipient. The learned retention coefficients range **0.280–0.646** over the observed 36-day calibration interval.

| Method | Day 92 endpoint RMSE | Population change after the cut RMSE |
|---|---:|---:|
| Carry actual day-57 cut | 0.22692 | 0.19101 |
| Return to early baseline | 0.18299 | 0.13594 |
| Continue measured late slope, all genes | 0.26542 | 0.23547 |
| Continue measured late slope, early axis | 0.21584 | 0.17771 |
| Contract only the early-axis deviation | 0.19020 | 0.14551 |
| Contract the actual cut toward the early baseline | **0.16272** | **0.10711** |

The full contraction improves on the early baseline in all 27 repeated folds and for all three different cut recipients. The observed-cut hold can otherwise be preferable to the early baseline on some cut inputs. A matching directly estimated shrinkage using linear time interpolation gives **0.16290** endpoint RMSE over the held 35 days. Direct exponential shrinkage with the same coefficient reproduces the stored-flow endpoint exactly. The gain attaches to the late observed calibration and the extent of the correction across RNA coordinates. It does not isolate a benefit of the exponential path or prove that a full measured transcriptome is necessary. [Adaptive protocol](LATE_UPDATE_PROTOCOL.md) · [Per-fold results](late_scores.json) · [Direct equivalence and held cut recipients](verification.json)

## Compact updates on independently scored RNA genes

The follow-up state uses 179 measured genes at day 57 and scores 128 disjoint RNA genes. Two static axes reduced post-cut change RMSE from 0.14955 to 0.12738 over a matched population-template update. Its endpoint RMSE was 0.15529, with 0.15457 for the template. A four-axis target-fitted state obtained 0.11017 change RMSE and the full-input direct predictor obtained 0.10846. [Protocol, controls, and saved-state verification](COMPRESSION_RESULTS.md)

## Research decision and reproduction

Keep the early-direction reversal as a diagnostic for fixed-rate candidate models. Keep the late, measurement-informed contraction as a reduced-complexity baseline for this single protocol. Test whether a smaller state preserves its measurable gain using independently selected molecular directions and additional true durations or branches. Current evidence is from one background and cannot validate personalized or multi-action forecasts. Original data, fitted states and all gene-level forecasts are on the authorized server. [Early fit input and output hashes](fitted.sha256) · [Late fit hashes](late_fitted.sha256) · [Independent replay hash](verification.sha256)

```bash
cd /root/autodl-tmp/lcw_sustained_rna_flow_20261211
P=/root/miniconda3/bin/python
src=/root/autodl-tmp/lcw_rna_barcode_state_20261211/merlin
export PYTHONPATH=/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/embedding_deps:/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages
$P -B stage_flow.py "$src/GSE299589_family.soft.gz" "$src/GSE299589_RAW.tar" result
$P -B late_update.py "$src/GSE299589_family.soft.gz" "$src/GSE299589_RAW.tar" late_result
$P -B verify_update.py late_result verification.json
```
