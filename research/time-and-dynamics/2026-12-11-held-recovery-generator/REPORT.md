# Scalar order, two-component state, and held recovery times

**A scalar deterministic state with a shared monotone readout fails a structural sensitivity check in the Patwardhan CTG panel. A positive two-component candidate restores the ability to express order effects, but fails the held-duration forecast.** In an independent P1040 xenograft study, observed tumor volumes did not show a robust reversal, even within this narrow structural test. The results warrant using the scalar family as a falsifiable baseline and rejecting both proposed upgrades as default mechanisms. [Protocols for structural and forecasting claims](PROTOCOL.md) · [Two-component protocol](MIXTURE_PROTOCOL.md) · [Independent P1040 protocol](PDTX_PROTOCOL.md)

## A limitation of scalar state that is independent of cut accuracy

The MDA-MB-231 workbook contains **108** full history-by-suffix rectangles. Under a unique deterministic scalar ODE, two ordered initial states remain ordered through any common prescribed actions. A shared monotone readout inherits that ordering. Under a scalar affine law and a linear readout, the two prefix contrasts \(x=Y_{AA}-Y_{BA}\) and \(v=Y_{AB}-Y_{BB}\) also satisfy \(x=e^{(k_A-k_B)t_2}v\) for one second exposure duration \(t_2\). Both share the row-specific vehicle denominator, and the shared final recovery multiplies both differences by the same factor. Neither a better prefix-state prediction nor changing from affine to state-dependent scalar drift can remove the order constraint. This argument applies to one deterministic state per history. It does not apply to arbitrary, potentially crossing scalar-state distributions summarized by their endpoint means.

**14/108** rectangles had opposite signs in the two observed mean contrasts. In **5/108**, the signs remained opposite for every combination of nonflagged parallel wells within the two arms of each contrast. With the same prefix and second action held, **7** pairs of recovery lengths showed such a sign change. These pairs reuse rows. The observed history contrasts have **22.6%** of their squared energy outside the best rank-one fit and **5.7%** outside rank two. Raw luminescence gives **20.9%** and **5.6%**. The fitted scalar contrast-rate relation reduced held orthogonal residual RMSE only from **0.2496** to **0.2380**. The source methods specify parallel triplicate culture wells in one experiment. The workbook has no independent cross-day or plate replicate identity. Interpret the per-arm ranges and descriptive rank within that assay and biological background. [Source workbook](https://doi.org/10.6084/m9.figshare.14362850) · [Original study](https://doi.org/10.1038/s41523-021-00270-4) · [Per-rectangle audit](rectangles.json)

## The observed cut and positive extra state did not restore generalization

Of the 432 endpoints each was held out once, with the entire prefix clock and entire recovery duration excluded from final fitting. Per fold, train on 288 arm endpoints and 16 distinct early observations. The cut is generated once for each history. Its state, and only that state and the known future action/timing, enter future transitions. Observed-cut variants are scored separately. Two-component growth rates are relative to the vehicle-normalized CTG readout. Type-specific effective growth plus symmetric exchange gives a nonnegative composition and can produce noncommuting action operators. The diagonal model and its age extension preserve commutation and provide dimension-matched and capacity-matched controls.

| Model | Endpoint RMSE | Change after cut RMSE | Double difference RMSE | Action regret |
|---|---:|---:|---:|---:|
| Full schedule direct, open | 0.16970 | 0.26518 | **0.18658** | **0.02033** |
| Full schedule direct, actual cut | **0.16568** | **0.16568** | 0.18818 | 0.02186 |
| Affine scalar, open | 0.29412 | 0.32635 | 0.35201 | 0.13523 |
| Affine scalar, actual cut | 0.28233 | 0.28233 | 0.34673 | 0.14664 |
| State-dependent scalar, open | 0.30029 | 0.34718 | 0.35266 | 0.11372 |
| Affine scalar plus age, open | 0.28305 | 0.35411 | 0.37555 | 0.12909 |
| Positive one-component, open | 0.28298 | 0.36148 | 0.36946 | 0.10461 |
| Positive diagonal two-component, open | 0.33522 | 0.34106 | 0.44289 | 0.10461 |
| Positive two-component plus age, open | 0.26870 | 0.29025 | 0.43426 | 0.10461 |
| Positive two-component exchange, open | 0.28577 | 0.32759 | 0.34500 | 0.15674 |
| Positive exchange, swap only the cut composition | 0.28859 | 0.32786 | 0.36212 | 0.15674 |
| Positive exchange, actual cut totals | 0.36222 | 0.36222 | 0.34991 | 0.15674 |

Zero double difference is **0.35293**. The exchange model's composition mattered for its double-difference error, and action regret was identical after swapping only the composition. For 36 equal-exposure order pairs, its AB-minus-BA RMSE was **0.44336**, versus **0.39664** for the commuting model's zero and **0.20048** for direct prediction. Clipping the same fitted direct predictions at the assay floor reduced open endpoint and double-difference RMSE to **0.16035** and **0.18578**. The negative result for shared positive dynamics persists on that common observation scale. For actual-cut models, predicted change and endpoint errors are identical because both subtract the same observed cut. Twelve endpoints are scored per fold, with all methods using the same observed endpoint rows. [Scalar fit outputs](generator_scores.json) · [Population and matched direct outputs](mixture_scores.json) · [Independent matrix-exponential replay](verification.json)

**Decision.** Retain ordered-scalar tests and the direct model for future falsification. The current scalar feedback and the fixed two-component exchange do not suffice for reliable new schedules. Increasing expressivity by one mechanistic state gave a specific within-model double-difference benefit and no reliable improvement over the strong comparator. Testing a richer learned state has value only when the cut or prefix supports reproducible differences in independent future responses, as distinguished from effects of assay scale, cohort age and technical variability.

## Hold the whole intermediate drug-free interval

An additional split excludes the entire intermediate recovery length across all early and late exposure durations. The earlier split could see the same bridge length with a different first exposure. In 27 full three-segment rectangles, the contractive shared flow had **0.30630** double-difference RMSE, the zero baseline had **0.30338**, and the matched affine direct model had **0.13316**. The amplitude trend changed when taking logs of the light readout on positive support. [Primary and strict splits, scope, and saved-state replay](BRIDGE_RESULTS.md)

## Independent P1040 volume check

The source has 61 recipients and 630 rows. The post-treated-origin panel has 44 recipients drawn from one donor background. At day 42, the predefined four CT and olaparib cells each have five observed recipients. The two contrasts of prior CT versus prior olaparib are **−0.3758** and **−0.3006** in mean log volume. Both intervals obtained by deleting any one recipient per arm cross zero. Across 69 supported positive-day rectangles, 3 point reversals appeared on both scales and none survived the deletion sensitivity on either scale. The work tests second-line group means on prescribed regimens, which have internal recurring schedules; it does not reuse the recipients as independent pretreatment donors or identify tumors' actual cell-state dynamics. [P1040 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7617242/) · [Independent result](PDTX_RESULTS.md)

## Reproduction

Reports, code, and compact aggregate evidence are local. All original assay files, fit outputs, and complete held predictions are in the authorized server workspace. The two-component verifier independently checks all 432 held endpoints and 4,752 saved-state continuations against matrix exponentials. Its maximum discrepancy was **5.00×10⁻¹⁵**. [Fit input hashes](generator_input.sha256) · [Two-component input hashes](mixture_input.sha256) · [P1040 provenance hashes](pdtx_audit.sha256)

```bash
cd /root/autodl-tmp/lcw_held_recovery_generator_20261211
D=/root/autodl-tmp
PY=/root/miniconda3/bin/python
prior="$D/lcw_follow50_20261203/external"
export PYTHONPATH="$prior:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1
source="$prior/raw/tnbc-27418406.xlsx"
$PY -B rectangles.py "$source" rectangles.json
$PY -B generator.py "$source" results
$PY -B mixture.py "$source" results mixture_results
$PY -B verify.py mixture_results results
```
