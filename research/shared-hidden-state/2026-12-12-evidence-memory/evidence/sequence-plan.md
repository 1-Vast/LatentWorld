# A blind test of suffix choice and a separate check of order

This registration follows inspection of the [publisher's workbook](https://static-content.springer.com/esm/art%3A10.1038%2Fs42003-021-02842-3/MediaObjects/42003_2021_2842_MOESM6_ESM.xlsx) headers and ranges and precedes EM12 scoring. It supersedes the coverage assumptions in the [discovery note](../analysis/sequential-route.md). The [paper](https://doi.org/10.1038/s42003-021-02842-3) already describes the effect direction. Use only `incoming/function/schedule.xlsx`, SHA-256 `b80f3c8a106a6df9623b3c54d522ac3d60c0d34cc633452d1f32a9e9354a9589`. Verify the digest, ZIP integrity, strings, both clocks and numerical ranges. Retain workbook labels including LY29004. No digitization, fitted synergy score, simulated observation or cross-figure imputation enters a target.

## What is observed

Figure 6b, sheet 16, reports one confluence curve per condition in MiaPaCa2 and HPAF. Both clocks run from 0 through 142 hours in two-hour steps. Use hour 24 as the nominal switch. Each line has two histories, vehicle \(V\) and PUH71 \(P\). Each history has a reference continuation and four active suffixes, pp242, AS703026, LY29004 and GDC. Figure 6c, sheet 17, covers only MiaPaCa2 from 0 through 120 hours at the same cadence. The [methods and legends](https://pmc.ncbi.nlm.nih.gov/articles/PMC8617294/) describe pooled imaging fields and three biological replicates per Figure 6 curve. These tables expose means without replicate keys. There are two contexts in a single study, one line in the order panel and no independently testable individual cultures. The field percentage may change with morphology or abundance.

## Primary test on Figure 6b

The first read stopped at the empty M2 clock heading in the secondary panel, before any calculation. Check that cell as blank and compare every M3 through M74 time against the same numerical clock as the first panel. No outcome field or test changed.

Train the empirical transitions on one complete line, then reverse roles. Freeze the same rule in both directions. No tuning on either score. Keep every target active curve hidden from the primary forecast, including its prefix. No outcome enters the model from another figure.

* **Blind.** Use only the target's mean hour-zero confluence across the two reference continuations. From this one origin, forecast both histories through hour 24 using the source line's corresponding reference transitions. Generate both four-action menus without observing a future target value.
* **Measured prefix.** Replace the predicted prefix by each target reference continuation through hour 24. This is extra aggregate information from parallel controls. It cannot establish an update to the same physical well.
* **Reference library.** Allow the entire target \(VV,PV,VK\) controls. Here only the four \(PK\) arms are held. Predict \(PV(t)+\Delta VK(t)-\Delta VV(t)\), with changes from hour 24. Compare adding an interaction transferred directly from the source against an interaction from the state forecast initialized with the measured prefix. Use the difference of the two histories' active-minus-reference changes. Include the proportional control \(PV(t)VK(t)/VV(t)\) when the denominator is positive. Score this budget separately.

### Distribution transfer

Express coverage as a fraction. Represent it by mass on vacant and covered field. For consecutive source fractions \(p,q\), use the two-state stochastic transition with the least moved mass. The vacancy-to-coverage probability is \(a=(q-p)_+/(1-p)\) and the reverse probability is \(b=(p-q)_+/p\). Set a zero over zero to zero. A new fraction \(x\) advances to \(a+(1-a-b)x\). The observed source transition fixes net flux only. The least-movement convention is one modeling assumption and gives the maximum nonnegative slope compatible with those marginals.

For a prefix, subtract its own first value from its observed or predicted coverage trace. Project this change vector onto the line segment joining the source reference change vectors for \(V\) and \(P\). Call the coordinate \(w\), setting it to one half if the segment collapses. The saved cut is the product of masses \((1-w,w)\) and the vacant and covered masses at the cut. Each suffix advances both components separately with the corresponding source transitions, preserving component mass. Read out the sum of covered mass. No suffix enters prefix construction. This distribution concerns the imaging field. Its two history components have no established biological identities.

Serialize one cut for both histories, reuse it for every suffix, reverse branch evaluation and check immutability. Compare progressive transfer against one jump from the cut to each horizon using the same stochastic rule, a weight obtained only from the current level, an explicit history label, cleared or exchanged history at fixed visible cut, persistence, last-action source curves, a common source menu, source history-specific curves and their cut-aligned increments. Clip extrapolated levels to the physical range. A closed form for one component is the source endpoint plus the initial discrepancy times \(\prod_i(1-a_i-b_i)\). Require agreement. This exact direct implementation precludes attributing an advantage to recurrence itself.

### Falsification

The primary endpoint is hour 142. Also report hours 48 and 120. Score factual levels, change since the cut using each forecast's own cut, time-weighted post-cut error and regret for minimizing confluence across the four active suffixes. Average the observed outcomes of predictions tied within \(10^{-10}\) percentage points. Compare history effects and all six differences between these effects across active suffix pairs, retaining the two line directions separately. Check changes of preferred suffix. Use within-history differences before the nominal switch and their history double differences as negative controls. A pre-existing difference weakens attribution to the switch. Demand lower branch error and regret than the direct and common controls in both directions and worse outcomes after history destruction before claiming decision value. A zero-regret comparator leaves no room for strict improvement. The two directions, repeated times and reused actions cannot support a population significance claim.

## Partial identification on Figure 6c

The sheet contains ten curves. It omits \(VP\) despite the figure legend. The earlier two-orientation calibration therefore cannot be trained as proposed. Do not borrow a control from 6b or 7. For \(K\) equal to Tb or LY, report the observed order difference \(PK-KP\) and the identifiable forward interaction \(PK-PV-VK+VV\). The adjusted order effect is

\[
 O_K=c_K+VP,\qquad c_K=PK-KP-PV-VK+KV.
\]

In percentage points, \(O_K\) belongs to \([c_K,c_K+100]\). Report a strict sign only if zero is outside. Under one shared missing control the difference \(O_{Tb}-O_{LY}=c_{Tb}-c_{LY}\) is identified. With separate missing controls its bounds widen by 100 points on either side. Before the switch compare \(PK-PV, KP-KV, VK-VV\), each with the same nominal history. Record hour 24 separately from earlier frames. Raw order differences already compare distinct first actions. These are schedule diagnostics. They do not constitute a fitted order predictor or an individual counterfactual.

Run `python -B schedule_sequence.py` in the EM12 root with Python and NumPy. Keep all curves and states in `studies/sequence/`. Publish only aggregate scores, controls, order bounds and verification metadata in `evidence/sequence_*`. Preserve the original design if any registered comparison fails.
