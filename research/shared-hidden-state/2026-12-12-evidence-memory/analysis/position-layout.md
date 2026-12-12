# How much can a fixed well layout explain?

**Post hoc sensitivity, 12 December 2026.** The [main design](../POSITION_TRIAL.md) scores held-day prediction on the published layout. A time-invariant additive well intercept cancels in each well's \(b_{30}-b_{22}\). The consequential ambiguity is **position-dependent change**. For example, add any function that is zero through \(b_{26}\) to the 17 h schedule response and subtract it at the three positions always assigned to 17 h. Every recorded value and every earlier placebo stays fixed. The isolated schedule ordering can still reverse. Blinding the model to well numbers and leaving out a day cannot resolve this equivalence.

The [assignment table](../evidence/placement_menu.json) and [coverage receipt](../evidence/placement_coverage.json) show 63 wells and 18,488 registered tracks complete over frames 124–188. The three conditions each use eight distinct well numbers across three days, seven per day. Each 17 h and 18 h observation is a single well per menu.

| Starting condition | Always stay | Always 15 / 17 / 18 h | Extra stay on day 1 | Stay on day 2, 15 h on day 3 |
|---|---|---|---|---|
| 1 | 45, 46, 47 | 42 / 43 / 44 | 41 | 48 |
| 3.164 | 26, 27, 28 | 31 / 30 / 29 | 32 | 25 |
| 10 | 21, 22, 23 | 18 / 19 / 20 | 17 | 24 |

## Two checks independent of the predictor

For a day and condition let \(g_j\) be the observed mean of the 17 h well minus the observed arm mean of its comparator, weighting wells equally. The primary contrast is \(D=g_{30}-g_{22}\). Against stay or 18 h, **both arms still have the same scheduled history through frame 168**. The last common block is \(q=26\). Thus

\[
D=\underbrace{(g_{26}-g_{22})}_{Z\text{ before divergence}}
  +\underbrace{(g_{30}-g_{26})}_{L\text{ after divergence}} .
\]

Both intervals span four half-hour steps. Report the signed \(Z\), whether \(D\) and \(L\) disagree in direction, and \(L-Z\). The latter removes a differential trend affine in block time. Against 15 h the last common block is \(q=22\). Report \(P=g_{22}-g_{18}\) for every comparison and \(D-2P\) for this one. It extrapolates twice as far. No post-cut observation enters a prediction. These contrasts expose pre-existing drift, without identifying which part reflects position, cell composition or noise. An exactly flat placebo leaves an unrestricted later shift possible.

The only change of assignment within a recurring position concerns 15 h. For each crossing position in the last column, subtract the average of the three permanent stay wells on the same day. Difference that gap between days 3 and 2, separately for \(b_{22}-b_{18}\) and \(b_{30}-b_{22}\). Apply the same calculation to the permanent 15 h position and compare the two 15 h positions on day 3. A position-specific day shock can explain the crossing result. No corresponding crossover exists for 17 h or 18 h. Recomputing \(D\) on the six permanent positions isolates changes in arm composition.

## Finite sensitivity bound for the frozen scores

For condition \(c\), let \(\rho_c\) be the largest across the three days of the within-menu range of **well** changes \(b_{22}-b_{18}\). Subtract an unknown bias \(\beta_w\) from each well's eight-step change, with \(|\beta_w|\le r_c=\lambda\rho_c\) and \(\lambda\in\{0,0.25,0.5,1,2\}\). One bias per well number applies across days. At \(\lambda=1\), the maximum pairwise disturbance \(2\rho_c\) equals the largest early spread extrapolated to twice the duration. This scale uses held measurements solely for a retrospective stress test. It gives no statistical coverage. A zero scale leaves the grid uninformative.

Within a menu the arms occupy disjoint positions. An arm can be lowest within tolerance \(10^{-8}\) exactly when its observed change is within \(2r_c+10^{-8}\) of the minimum. The smallest radius admitting a tie is half the nonnegative second-best gap after subtracting tolerance. Each menu's possible set is marginal. The same biases may prevent joint attainment across days.

For the joint model comparison, let \(H\) map position biases to the three 17 h contrasts by the actual well weights. With original prediction errors \(e_M=\hat D_M-D\), compare T to \(B\) in D, Sum and O using

\[
\min_{\beta}\operatorname{mean}_{\text{days, conditions, pairs}}
\left[k^2(e_B+H\beta)^2-(e_T+H\beta)^2\right],
\qquad k\in\{1,0.95\}.
\]

The common disturbance makes this a concave quadratic. A minimum occurs at a corner. The conditions have disjoint positions, so enumerate just \(2^8\) corners per condition, averaging across days **before** minimization. Minimizing separately within each day relaxes the shared-position assumption and supplies a lower bound. A negative minimum exhibits a perturbation breaking that RMSE inequality. A nonnegative value protects only the specified inequality within the chosen box, conditional on frozen predictions. This says nothing about training on another layout.

An independent check is available at \(k=1\). Denote the nine contrasts for each condition by subscripts \(c\). The quadratic terms cancel, so the fixed-position minimum equals

\[
\mathrm{MSE}_B-\mathrm{MSE}_T
-\frac{2}{27}\sum_c r_c
  \left\|H_c^\top(e_{B,c}-e_{T,c})\right\|_1 .
\]

## Audit output

[The summary routine](../placement_layout.py) accepts only the main run for scoring. Its four CSVs under `evidence/position_layout_*.csv` label every row post hoc. `pairs` contains 27 decompositions, `cross` six crossover checks, `ranking` 90 menu sensitivities and `bounds` 30 model comparisons. At zero radius the RMSEs should match the primary five-seed ensemble. The registered decision rules remain unchanged. Only three days contribute and training folds overlap. No permutation of assigned positions, cell-level sample size, nominal confidence level, individual counterfactual or clinical interpretation is justified by this audit.
