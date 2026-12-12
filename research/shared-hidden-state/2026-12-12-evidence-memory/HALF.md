# Fixed-half replay on two-edge RNA registrations

Run from this study directory against existing sealed inputs.

```sh
python -B half_replay.py new clock
python -B half_replay.py dev test transfer
python -B half_replay.py new clock --compare-jk
```

The first command covers the frozen fasting, meal and bed-rest registrations wherever each provides two supported edges. The second is optional and uses the earlier sealed registrations if available. The optional comparison includes saved J and K endpoints and reconstructs K from its frozen full-model seeds. Run each selected role once per destination. The script requires a fresh directory under `studies/half/`.

## Inputs and equality checks

The runner processes registrations with exactly two edges and three columns. Registered support lists, held rows, groups and scoring units stay fixed. Each edge is centered on its own training support. Initial queries and final predictions use the existing training-origin and destination offsets. The compact endpoint is also scored after applying its original per-task affine reader and offset. Prediction code reads query RNA at the origin alone. Registered H and I forecasts are read for numerical checks. Held target RNA is loaded by the scorer after the new forecasts are sealed.

On eligible paired support, `memory` is fixed half from the common H cut. The diagnostic checks its equality to the average of full H and local H, the archived I half, and the origin-only compilation of the second RBF logits. It also checks the direct-slope identities and the equality of the remaining half correction to the change in second-edge residual weights. If the registered risk fit lacks sufficient support, the replay follows I's local fallback. The paired shortcut in that case uses the same local coefficient. The output reports the fallback count. The I calibrated rollout can have a different middle from fixed half.

The paired `D1` refits a single origin-to-endpoint H edge. `D_half` uses the same origin kernel with the composed, half-shrunk slope, and `local_D1_average` averages the local path and `D1`. The four `kernel_*` forecasts vary the first-edge nonlinear correction in the second RBF argument and switch propagated diagonal variance on or off in that argument. They hold the explicit linear current and history terms fixed. The affine transfer and the origin tangent are compiled controls with no nonlinear evaluation at a query's predicted middle. The transferred-label control applies the fitted second edge to first-edge support destinations and transports those fitted values via the origin kernel.

On separated support the half rule reduces to local H. Each support block appears in only one edge. The chain slope, transferred labels, affine transfer and tangent remain available. These controls never pair different donors' records or estimate an origin-to-endpoint slope from unobserved pairs. The same two-by-two kernel substitutions apply to the local forecast.

With `--compare-jk`, the K terms separate its final history-to-local weight ratio, its final pooled shrinkage and the effect of its own prefix, evaluated at fixed half. The script checks the sum per seed, averages predictions over seeds, decodes with the same reader and checks against archived K. The prefix term includes both mean and variance changes. Its internal K-specific two-by-two decomposition is outside the current replay.

## Outputs and interpretation

- `studies/half/` holds sealed blind prediction arrays, internal variance on the transition axis, and separate diagnostics with the input-seal hashes. The scorer reads held targets from the existing H archive.
- `evidence/half_<roles>.csv` reports raw and centered endpoint RMSE. Coordinates, windows within scoring unit, units within group and groups receive the same weights as the existing scorer.
- `evidence/half_<roles>_paired.csv` reports paired half-minus-comparator increment energy, MSE saved by half, group wins and a paired group-bootstrap RMSE interval. Centered MSE improvement uses the existing within-task centering convention.
- `evidence/half_<roles>_components.csv` reports raw RMS effect magnitudes and signed MSE contributions. The main effects of the kernel substitutions average over both settings of the other factor. The interaction is the joint cross difference. K allocates its exact excess MSE over half using the inner product of each increment with the sum of the two endpoint errors. Positive `mse_saved` on a K row is excess error avoided by replacing K with half for that component. Group-level intervals on small cohorts are descriptive.
- `evidence/half_<roles>_checks.json` records code hashes, maximum identity errors and fallback counts.

A difference from `D1` alone admits shrinkage as an explanation. Comparison with `D_half` tests the residual reweighting at the second edge. Comparison with affine transfer and the four substitutions helps separate nonlinear matching from Gaussian smoothing. Exact compilation means these comparisons concern the fitted rule and its inductive restrictions. They cannot establish additional information at the unseen cut or identify a donor's biological trajectory.
