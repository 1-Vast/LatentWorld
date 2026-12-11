# Can midpoint RNA improve later barcode composition prediction?

**An RNA contribution survives a held history for one prefix and two measured suffixes. It does not generalize across all three prefixes or improve the overall composition difference between actions.** The benefit is largest after the initial dabrafenib–trametinib treatment, under the measured cisplatin and CoCl₂ successors. Using two RNA cell halves to emphasize shared covariation did not improve over ordinary future supervision. Retain the ordinary three-axis representation as a local candidate and keep the split-half comparison as a diagnostic. [Frozen protocol](PROTOCOL.md) · [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11003565/)

## Exposure and scoring units

Reconstructed the cut RNA groups from the author object before reading any terminal gDNA criteria. After matching barcodes and requiring four cut RNA cells and ten cut gDNA reads per clone, 207 prefix–clone states from 205 distinct clones qualified. The three prefixes contributed 76, 71 and 60 states. The observed cohort accounted for 19.3%, 47.7% and 19.2% of the respective total initial cut gDNA mass. All 561 matched 28-day gDNA outcomes, including 72 with zero reads, enter scoring. The held routes reproduce the same assays from one parent culture. The 15 folds reuse that culture. The exercise never selects on recovery of late RNA, and relative gDNA fractions do not determine how many cells were still alive. [Cut extraction](extract_cut.R) · [Assay sources and units](../../second-action-decisions/2026-12-04-second-core/decision-time/barcodes/SOURCE.md) · [Coverage and results](scores.json)

## What the predictive state retained

The model stores each cut state once. A suffix chooses an effective log-rate on its shared state vector. Its output is then normalized across the eligible cohort. At the only common observed duration, those outputs exactly equal a direct regression with the same state features. The state comparison isolates the value of RNA rather than the value of a continuous generator. Untreated gDNA carry is the pre-exposure reference evaluated on the scored cohort. Observed-cut carry is an update with no estimated drug change. Remaining methods use the same actual cut DNA and first-stage action references. A full-width direct model tunes its RNA penalty inside each training fold.

| Model | All-prefix log double difference RMSE | All-prefix endpoint JSD | Dab/Tram-prefix log double difference RMSE |
|---|---:|---:|---:|
| Pretreatment abundance carry | 5.6054 | 0.3868 | 7.0314 |
| Observed cut abundance carry | 5.6054 | 0.2480 | 7.0314 |
| gDNA state and action references | 5.3608 | 0.2476 | 6.4956 |
| Three ordinary RNA principal axes | 5.3676 | 0.2500 | 6.4840 |
| Three RNA axes fitted to future gDNA | **5.3122** | 0.2438 | **6.1955** |
| Three split-view future axes | 5.3218 | 0.2447 | 6.2142 |
| Split-view axes, only RNA state swapped | 5.5559 | 0.2611 | 6.6854 |
| 128 inputs, inner-tuned direct | 5.3584 | **0.2434** | 6.5210 |

For the three-axis ordinary and split-view states, log double differences were slightly worse after cisplatin and worse after CoCl₂ than with gDNA alone. The net effect is mainly Dab/Tram. The half-L1 error of the difference between two suffix compositions, calculated within each eligible held cohort, was **0.6862** for carry, **0.7418** for gDNA alone and **0.7706 / 0.7690** for the two fitted RNA-state variants. This distinguishes modest clone-relative log-response information from calibrated composition prediction for the two action plans. The full-width direct reference remains slightly better for the endpoint JSD. No selection regret is scored without a measured functional utility. [Per-fold estimates and swaps](scores.json)

## Robustness and mechanism decision

On the Dab/Tram prefix, the ordinary future projection improved the gDNA control by **0.3001 RMSE** on the pooled outcomes. The gain is **0.2794** when scored against the designated primary technical file and **0.3402** against the disjoint remainder, evaluated after putting the two files on their common supported library depth. CoCl₂→Dab/Tram has only one archived file, so the split check is limited to the other seven routes. The RNA swap harmed the Dab/Tram result on both separate files. With the pooled counts, increasing the scoring pseudocount from 0.5 to 10 does not change the gain direction. Removing any one held Dab/Tram clone after fitting leaves a gain range of **0.0590–0.3599** for the ordinary future projection. All these are retrospective robustness checks in this culture and the split files are resamplings of the same underlying DNA. [Assay, held-label perturbation and score coverage](outcomes_audit.json) · [Pseudocount and clone sensitivity](verification.json)

**Decision.** Retain this local cut RNA contribution as a result on held first-history combinations. Withhold adoption of the split-view training rule or use of these scores to select an action. The ordinary and split-view axes give similar scores, the gain varies by prefix, and preserving identity improves log effects without recovering population branch mass. In a complementary same-cell FISH experiment, later branch effects were reproducible while the extra measured coexpression at the cut was unreliable. The marginal state improved a fixed supported branch. These two experiments constrain what additional molecular information the state should retain at this measurement budget. [Independent assay design in the same line](../2026-12-11-ap1-branch-memory/FISH_JOINT_RESULTS.md)

## Reproduction

All raw inputs, full prediction vectors and fitted states are in the authorized workspace `/root/autodl-tmp/lcw_rna_barcode_state_20261211/`. The cross-check recovered **2,415,666** raw RNA group–gene sums from the earlier extraction and replayed **3,366** legal model paths from saved states with a maximum absolute difference of **3.55×10⁻¹⁵**. Changing the entire held Dab/Tram late count table left 135 prediction, state, parameter and metadata arrays exactly unchanged across its five held clone folds. [Inputs](inputs.sha256) · [Saved-state verification](verification.sha256) · [Holdout audit](outcomes_audit.sha256)

```bash
cd /root/autodl-tmp/lcw_rna_barcode_state_20261211
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
G="$D/lcw_barcode_flow.EWRZ8MK4"
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
$P -B barcode_state.py cut "$G/counts-pooled.npz" result
$P -B verify.py result cut "$D/lcw_clonal_rna_branch_flow_20261211/HALVES" verification.json
$P -B audit_outcomes.py cut "$G/counts-pooled.npz" "$G/counts-primary.npz" result mutated outcomes_audit.json
```
