# How many coordinates at the shared cut are actually hidden?

This supplement was specified on inspection of the [model](../placement_model.py), using the [design](../POSITION_TRIAL.md) before fitting the real four-arm test. The primary test and thresholds stay in force.

For each fitted seed the open-loop update reads
\[
y_t=o_{t-1,3}+v^\top h_t,\quad o_t=(o_{t-1,2},o_{t-1,3},y_t).
\]
Hence at the cut \(v^\top h_{22}=o_{22,3}-o_{22,2}\). For \(v\ne0\) define \(e=v/\|v\|,\ Q\in{\mathbb R}^{3\times 2}\) with \(Q^\top Q=I,QQ^\top=I-ee^\top\). An exact representation on reachable blind states is
\[
 (o_t,q_t),\qquad q_t=Q^\top h_t,\qquad
 h_t=e(o_{t,3}-o_{t,2})/\|v\|+Qq_t .
\]
The initial hidden state is zero, so use a separate initialization for the first step. After the first update this reproduces all predictions recursively with two extra coordinates, without refitting. Indeed, substitute the reconstruction into the next step and project the next hidden activation. This establishes an **upper bound** on additional predictive coordinates. If \(v=0\), all increments are zero and history is irrelevant to the output. A restart with real observations breaks the identity unless the predicted increment is retained separately. This argument uses fixed weights and the specific additive readout.

## Supplemental tests, declared before fitting

1. Check the reconstruction after each open-loop step using a two-column orthonormal basis. Verify the predicted prefix, all four branches and the exact equality of the increment at the cut. Record the maximum absolute error and any zero readout.
2. Repeat the original hidden deletion and all 42 within-group donor substitutions while preserving the visible increment. Replace \(q_i\) by zero, the mean of the other six same-group predictions or \(q_k\). Leave the recipient's visible cut unchanged. Report primary RMSE, factual change RMSE, ranking and regret at the original aggregation. Include \(h_i'=e(e^\top h_k)+QQ^\top h_i\) and zeroing only the readout direction as complementary diagnostics. This last pair deliberately violates the identity. For all substitutions report any hidden coordinate outside the range of tanh. Staying inside the cube is necessary and generally insufficient for reachability. For sensitivity to out-of-range results include the furthest convex movement toward the proposed private substitution that stays inside the closed cube. Keep each readout and each seed fixed. Do not revise the original screening decision using these diagnostics.
3. At fixed initial dose and \(b_{20}\), consider the map \(\phi:(b_{18},b_{19})\mapsto(\hat b_{21},\hat b_{22})\). Calculate its two singular values at the actual blind starts for each seed. If the Jacobian is nonsingular, the inverse function theorem gives a local observable chart: the hidden coordinates are also functions of the visible cut in that neighborhood. Report ranges and conditioning, not global invertibility or a claim that hidden state can be removed from arbitrary long sequences. Very small singular values make inversion unstable. All methods get the same raw inputs, so no deterministic forecast can add information to the full origin.
4. Keep the complete reassignments of the primary design as recipient-cut diagnostics. When a visible cut is itself displaced, also calculate factual changes using that displaced cut as the baseline. This only affects the stress test. Hidden-only substitutions leave the two versions identical.
