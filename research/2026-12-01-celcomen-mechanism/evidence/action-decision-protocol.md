# Frozen one-step action decision replay

Frozen on December 1, 2026 before scoring. The question is whether the archived shared response head improves decisions based on a prespecified scalar cost in held-out cellular backgrounds. The starting point is the Round 4 frozen endpoint predictions. This secondary analysis reuses three development-exposed cell lines.

## Objective and aggregation

For each 24-hour treated well, cost is the RMS departure of its observed 256-gene population mean from the matched line, repeat and plate control mean. Minimize this cost among the already measured treated candidates on the same line, repeat and plate. A vector prediction supplies its RMS departure from the same control, using its stored predicted delta. Low departure is an expression-scale objective with unknown relation to treatment benefit.

- Each plate with at least two treated candidates contributes the observed top-1 regret. For predicted ties, average the observed costs of all predicted minimizers uniformly before subtracting the smallest observed cost. Use absolute tie tolerance `1e-10`, relative tolerance zero.
- For each unordered within-plate candidate pair, concordance is one if predicted and observed cost differences have the same direction, zero for opposite directions and 0.5 if either difference is tied. Repeat for pairs with identical recorded dose and distinct drugs. Keep this subset within each plate.
- Average candidates' pair scores within each plate. Average eligible plate metrics equally within each line, then lines equally. Provide repeat-specific results with the same plate-then-line calculation. A plate without same-dose pairs is omitted only for the corresponding metric. Include coverage counts. Score each seed independently, then average scores over seeds. Report the three line results individually. The sources of dependence include shared controls, repeated conditions and two repeats from each of only three environments.

## Arms and information

| Arm | Label and selection budget |
|---|---|
| `shared_scratch`, `additive_latent` | Reuse archived vector predictions for seeds 7, 17 and 29. Each fold fitted 88 vector endpoints from repeat 1 in the other two lines and selected a training step on their 88 repeat 2 endpoints under archived expression RMSE. |
| `additive_ridge` | Reuse the archived vector prediction. The same 88 training and 88 validation endpoints were used to fit and choose the expression Ridge regularization. |
| `condition_shift` | Reuse the archived mean response vector for the same condition, fitted on the two other lines' repeat 1 vector labels. |
| `direct_condition_cost` | Use the mean observed scalar cost for that exact drug and dose in repeat 1 of the two training lines. The 88 scalar training labels directly optimize squared scalar cost under a condition-means model. No validation labels or hyperparameters. |
| `dose_only_cost` | Use the mean observed scalar cost for that recorded dose in repeat 1 of the two training lines, pooling drugs. The 88 scalar training labels and the categorical dose only. No validation labels or hyperparameters. |
| `persistence` | All predicted deltas and costs are zero. Equal-cost treatment ranking gives exactly 0.5 pairwise concordance and the regret of a uniform random candidate on each plate. |
| `other_repeat_same_line` | Match observed scalar costs for the same line and recorded condition from the other repeat. This uses 44 held-line endpoint labels from the other repeat as privileged information per test repeat, for descriptive repeatability. It can cross plates in the reference repeat. |

## Input contract and acceptance

The archived prediction row mapping is the ascending indices returned by `np.flatnonzero(lines == held)` in Round 4 `split_cases`. Check every reused prediction row against the original scored line, repeat, plate and well key and archived expression RMSE. Verify that matched reference vectors are identical within each plate and every treatment/depth combination used in matching has one well per line and repeat. Check that persistence has exactly 0.5 concordance for both pair sets and produces the expected random-selection regret. Compare by absolute regret and concordance without selecting or tuning a new vector model. Record agreement and variation across lines and repeats. No inferential intervals are prespecified for three previously used independent environments.

Pinned SHA-256 input files relative to `research/v4/r3_deep/round4`:

| File | SHA-256 |
|---|---|
| `wells.npz` | `301d03223986afb913afc6c11e1c0ceaae1347a9ba09a9c2a13660665cb3c795` |
| `evidence/predictions.npz` | `114644cd2a553879771921caff27d1970b041741a33654f72592b4f9ef238978` |
| `evidence/unit_scores.csv` | `8d8486be0c1e407ac1fd288d9bc9957698f9581816be988aee481ff5e5b7141f` |
| `run.py` | `6dbf4002c719d0b6f8cec6fc65b4bdb0d5526cecf640ee456c53481600fa1384` |
