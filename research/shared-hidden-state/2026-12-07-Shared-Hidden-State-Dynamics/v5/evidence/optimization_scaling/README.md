# E03 · Frozen natural D2 optimization and capacity

**Longer training and larger models substantially improve the auxiliary fit on frozen natural D2. Every tested configuration has higher seed-pooled historical endpoint RNA error than the common reference.** The comparison covers three temporal-label budgets, three seeds and 96 CUDA checkpoints. One run on the shared RTX 4090 took 14 min 48 s from launch to the completed evidence file. [Full curves](curves.tsv) · [Figure](curves.png) · [Execution receipt](gpu_receipt.txt)

| State dimension | Encoder width | Mean training MSE at 100 → 20,000 | Development endpoint RMSE at 100 → 20,000 | Historical endpoint RMSE at 100 → 20,000 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 0.492182 → 0.341756 | 0.137453 → 0.137798 | 0.133157 → 0.133041 |
| 32 | 24 | 0.259868 → 0.098486 | 0.134699 → 0.133222 | 0.132857 → 0.134886 |
| 64 | 24 | 0.238564 → 0.084403 | 0.136022 → 0.132958 | 0.133917 → 0.133102 |
| 128 | 24 | 0.206719 → 0.080656 | 0.134507 → 0.137443 | 0.136152 → 0.135534 |
| 8 | 128 | 0.449582 → 0.320658 | 0.137920 → 0.138044 | 0.132860 → 0.132551 |
| 128 | 128 | 0.119517 → 0.001898 | 0.135232 → 0.139345 | 0.136065 → 0.141249 |

The table uses all 82 fit windows, the true-response auxiliary target and predicted-midpoint input to the independent endpoint reader. Endpoint RMSE takes the square root after pooling MSE across seeds and giving equal weight to trajectories within culture and to cultures. The common-reference endpoint RMSE is 0.136788 on development and 0.130828 on history. The best pooled historical prediction anywhere in the full-window grid is the shuffled-response control at 0.132442. The full-window historical shared-recursive minimum is 0.131960. The 22- and 42-window budgets also show no pooled historical advantage over their own common references. [Per-edge GPU scores](gpu_per_edge.csv) · [Per-seed and pooled metrics](curves.tsv)

| Attribution | Disposition |
| --- | --- |
| `OPTIMIZATION_LIMITED` | Supported for the original auxiliary fit. At its original dimension 8 and width 24, 20,000 updates reduce training loss by 30.6%. The same comparison changes historical predicted RNA error by 0.000116 and remains above the common reference. |
| `CAPACITY_LIMITED` | Supported for fitting the auxiliary objective. At 20,000 updates the width-128 comparison goes from 0.320658 at dimension 8 to 0.001898 at dimension 128. The widest state's historical RNA error rises across the run. |
| `DATA_OR_OBJECTIVE_LIMITED` | Supported as the remaining diagnosis under this protocol. The width-128 model nearly eliminates the fit objective, and the historical prediction remains above the reference across dimensions, steps and label budgets. This comparison cannot separate insufficient trajectory coverage, auxiliary target mismatch, the pooled input representation and limitations of the fixed readout. |
| `INCONCLUSIVE` | Independent generalization and the relative contribution of those remaining factors are unresolved. Both evaluation roles were previously exposed. The wider runs show continuing changes in auxiliary fit and historical error through 20,000 updates, so the grid provides a bounded diagnostic of the historical unlimited-step hypothesis. |

At fixed width 24 the relative singular-value threshold \(10^{-5}\) gives 24 directions in every checked 32-, 64- and 128-dimensional state. The 128-by-128 arm reaches all 128 directions by 1,000 steps and keeps that measured rank at later checkpoints. In the original 8-by-24 arm, historical predicted correction cosine is −0.0799 at 100 and −0.1041 at 20,000. The 128-by-128 arm increases historical correction cosine from 0.0947 to 0.0965 across those checkpoints and its predicted endpoint RMSE increases. The tables retain correction energy and alignment to distinguish magnitude from direction. [Optimizer, variance, rank and exposure ledger](optimizer_progress.jsonl)

E03 uses the released LW-STATE-006 natural differentiation comparison. The immutable CPU replay and the GPU scaling run use the archived 16-dimensional R1b population means, 252 fit edges from 107 trajectories, the published endpoint targets and masks, and the frozen roles and support intersections. The endpoint evaluator uses 22, 42, or 82 fit windows, 33 development and 43 historical evaluation edges, and the original independent Ridge readers with penalty 100.

## Protocol

- The historical replay uses the exact v4 script and its CPU budget at 100 Adam updates. Its two files match the published files byte for byte. [Checksums](exact_100_cpu_sha256.txt)
- The GPU grid follows the [fixed launch configuration](../../configs/e03_optimization.json). Each seed and architecture advances through 100, 1,000, 5,000 and 20,000 updates from one initialization. Batch and effective batch are both 252, with one exposure per row per update and 5,040,000 row exposures at 20,000 updates. The GPU run uses FP32 CUDA fused Adam without TF32 at the historical learning rate of 0.01. The exact CPU replay provides the numerical reference for the hardware change.
- Response arms compare state dimensions 8, 32, 64 and 128 at Encoder width 24. Width 128 is crossed with dimensions 8 and 128 to separate width and state capacity. Every arm retains one pooled population input token. That legacy representation uses an affine state projection, so for widths of 24 the centered state matrix has a mathematical rank ceiling of 24 regardless of the declared state dimension. The logged spectrum includes floating-point noise. Increasing state width also changes the effective penalty of the frozen Ridge reader when standardized coordinates are correlated.
- The reconstruction-only and within-schedule shuffled-response controls use the historical dimension 8 and width 24. PCA, common reference, direct and persistence controls, independent readers, and correction decomposition use the v4 evaluator. Every checkpoint is published across both exposed roles and all fractions. The views were used for diagnostic evaluation.

## Controls

- A synthetic rank-three response with known phase translation and identity reconstruction converges on one batch. The response MSE falls to \(4.39\times10^{-7}\) and rises to 0.3048 under within-phase input permutation. The finite-difference gradient agrees to \(5.0\times10^{-12}\). [Synthetic and gradient evidence](preflight.json)
- On six real fit edges the original 8-dimensional model reduces the single-batch objective from 2.756 to \(3.64\times10^{-14}\). Adding 8 to the endpoint labels in 208 development and historical populations changes scores, with bitwise matching encoder inputs, 3 fitted encoders, 24 Ridge fits and 124 prediction arrays. Poisoning covers the RNA scoring labels of one historical seed at the full budget. [Natural batch and label isolation](label_controls.json)

## Reproduction

Use the archived AutoDL environment and a new output directory. The v4 directory is the historical immutable release. The GPU scaling run started in `/root/autodl-tmp/lw_state_007/20261208/e03`.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
PRIOR=/root/autodl-tmp/lw_protocol_20261207
STATE=/root/autodl-tmp/lw_state_002
V4=/root/autodl-tmp/lw_state_006/20261207

CUDA_VISIBLE_DEVICES= "$P" -B "$V4/natural_proxy.py" --prior "$PRIOR" --state "$STATE" \
  --budget "$V4/BUDGET.json" --out exact_100_cpu_replay
CUDA_VISIBLE_DEVICES= "$P" -B scripts/e03_label_controls.py --prior "$PRIOR" --state "$STATE" \
  --v4 "$V4" --out label_controls_replay.json
"$P" -B scripts/e03_optimization.py --prior "$PRIOR" --state "$STATE" \
  --v4 "$V4" --config configs/e03_optimization.json --out gpu_scaling_replay
```

Rebuild the local tables and figure using the returned evidence.

```bash
E=evidence/optimization_scaling
python -B scripts/e03_summarize.py --scoring "$E/gpu_per_edge.csv" \
  --baseline "$E/exact_100_cpu_per_edge.csv" --progress "$E/optimizer_progress.jsonl" \
  --out "$E/curves.tsv"
python -B scripts/e03_plot.py
```
