# Can a shared forecast distinguish equal-duration pulse schedules?

This protocol follows inspection of the public paper, reader and array metadata and precedes scoring. The [paper, Figure 2 and Methods](https://doi.org/10.1038/s41467-025-62837-0) already report response differences. Blindness refers to held numerical trajectories during fitting and prediction. This small signaling study tests a separate transfer rule. It does not validate the frozen RNA models.

## Clock, signals and units

Use [ExpData.mat](https://github.com/recleelab/D2FCSquared/blob/main/Data/ExpData.mat) as `incoming/function/pulses.mat`, SHA-256 `37dbc9f7748bce1379908d2affdbe2f8ad59118ab8cf35bc284028097216cf70`. The [reader](https://github.com/recleelab/D2FCSquared/blob/main/Functions/GetMeanNuclearRelAExpData.m) averages measured RelA_FC across columns. Its published subset has nine scenarios. Verify all 15 keys in the supplied file. The [plotting code](https://github.com/recleelab/D2FCSquared/blob/main/RunAverageIKKTrajectory.m) places the 46 observations on MATLAB's 0:4:181 grid, ending at 180 minutes. The methods confirm four-minute imaging. A gap is elapsed **off** time between pulses. Count and width determine on-time. Use half-minute input bins from nominal time zero, with no fitted delay or interpolation of observed outputs. Nominal pulse timing does not establish exact fluid arrival at each cell.

The outcome is one mean nuclear RelA fold-change trajectory per U2OS condition. All first frames equal one. No measured or generated IKK, curve fits, future target values, target cell counts or individual cell features enter blind prediction. There are no batch identifiers. Columns and repeated frames do not establish biological replication. This is a schedule forecast for group means with no RNA, viability, disease or clinical endpoint.

## Frozen splits and decisions

* Hold out every two-pulse schedule together (four gaps), then every three-pulse schedule together (three gaps). These are the two primary menus. At minute 4 their respective inputs are still identical within each menu. Save one predicted state per menu, check it on reload, branch in both orders and verify that dropping the suffix leaves the prefix intact. Repeat at minute 8 using only gaps of at least 10 minutes, while keeping the entire family excluded from training. These nested menus reuse observations.
* Separately hold out the four-pulse schedule, then **all five** single pulses and score the six-minute single. Both give factual checks without within-family choices. For a joint comparison at time zero hold out all nine schedules with six minutes of on-time. The six remaining supports contain no repeat. The interaction is then unidentified and must have zero fitted coefficient. Check agreement with the model that omits it. Keep results separate across splits.
* For each held condition use only the nominal input through the current forecast time. Fit on other whole conditions. Average cells within each condition first. Use equal weights for the 45 noninitial frames and for each support condition.

## Causal input filters and direct controls

For bin \(i\), let \(u_i\) be the binary input and \(o_i\) its rising-edge indicator. Initialize \(m,q\) to zero. Feed four channels \(w_i=(1_{i=0},u_i/2,o_i,o_i m_i)\). Update

\[
 m_{i+1}=e^{-0.5/12}m_i+u_i/2,\qquad
 q_{i+1,j}=e^{-0.5/\tau_j}q_{i,j}+w_i .
\]

Use \(\tau_j=2,4,8,16,32,64,128,256\) minutes. Predict \(1+\beta^\top\mathrm{vec}(q)\) every eight bins. The last channel carries earlier exposure into later onsets. Verify the same prediction by independent finite sums over prior inputs. This exact direct representation rules out attributing an advantage to recurrence itself. The state encodes the assigned input. It has no identified intracellular interpretation.

Compare dropping the interaction and refitting, dropping both onset channels, and a flexible direct convolution of clock, exposure and onsets with piecewise linear kernels at eight-minute knots from 0 through 184 minutes. At a shared cut also zero only \(m\), preserving all visible and filtered values, or suppress all later inputs. Include a common training mean, the available training single-six curve and a flat prediction. Standardize columns by training RMS with a floor of 0.1. Minimize mean squared error plus ridge on standardized coefficients. Choose the penalty from \(10^{-5},10^{-4},\ldots,1\) by leaving out whole support conditions. Use the smallest penalty for exact ties.

Two intervention-only lookups test whether the schedule itself suffices. At each frame average the contemporaneous responses of support conditions with the fewest mismatched input bins so far. For a second lookup average all repeated support schedules until the second target onset has appeared. Then use the nearest off gap among those supports, averaging ties. Omit this second lookup where the support or target lacks repeat schedules. A shortcut matching the best choices leaves no demonstrated decision advantage over that shortcut.

**Extra observation budget.** At minute 4 or 8 reveal one equally weighted mean of the held arms at that time. All continuations share that scalar. Also report disagreement between their actual readings before they branch. For the interaction model and direct convolutions, set the observed cut to this scalar and carry its innovation \(d\) relative to the forecast. Compare a fixed correction \(d e^{-(t-c)/24}\) and a fitted correction. For the latter regress future residuals on this fixed term and on \(d\) times a 24-minute exponential trace of onsets at or after the cut. Learn two slopes using only support trajectories with nested leave-condition-out predictions and fixed ridge \(10^{-3}\) on the raw design under mean loss. The fixed correction cannot change a ranking. The second term permits a change. This pooled update requires access to parallel groups before divergence and cannot measure a same-cell counterfactual.

## Criteria and audit

Report post-cut trajectory RMSE, error at the cut, and time-averaged excess fold change over minutes 40–180 by trapezoidal integration. All six-minute inputs have ended before this window. For menus report pairwise late-response contrast RMSE and regret for choosing the largest observed late response, averaging realized scores across predictions tied within \(10^{-10}\). Also compare late changes from each arm's own cut to detect imbalance. A favorable timing result requires lower contrast error and regret than both refitted onset and flexible direct controls in **both** primary menus, with degradation on clearing history. The measured update must improve on its blind counterpart and the same-budget direct alternatives to support extra decision value. A zero-regret comparator precludes strict improvement. These small overlapping folds permit descriptive falsification only.

Run `python -B pulse_test.py` from the EM12 directory with NumPy and SciPy. Keep full curves, cut states, coefficients and choices under `studies/pulse/`. Export only aggregate metrics and checks under `evidence/pulse_*`.

## Boundary of the switching evidence

The [Peyre et al. study](https://doi.org/10.1038/s44320-025-00150-0) supplies a [Figure 5 archive](https://static-content.springer.com/esm/art%3A10.1038%2Fs44320-025-00150-0/MediaObjects/44320_2025_150_MOESM6_ESM.zip), SHA-256 `c8c1e413e185d8c6485764685ccdd68c3189977b95407e0282fa7a92eb541eef`. Figure 5B has Rep and Alt at 0, 24, 48, 72 and 96 hours without replicate IDs. Figure 5C gives 5, 5, 4, 4 and 3 unlinked values for Naive, T2, TBQ2, T3 and T3TBQsurv2. Figure 5E gives three values for each of four conditions without IDs. These tables document switching coverage only. Row positions cannot establish paired AB and BA trajectories.
