# R8 future-state development

## Frozen at 18:13 China time, December 1, 2026

The affected claim is that a state reader can improve future population means under a split that matches deployment. Reuse the Cuomo and cross-study-deduplicated Jerber components from R6/R7 as development evidence. A known target phase admits training-side target-stage labels. A strict tail allows training labels only through the query source phase. Score mean of per-population gene RMSE within each independent held-out connected component and macro-average those components. Freeze source panel and physical split from prior work. Poison prohibited future labels with a large constant and check identical predictions. Cuomo's three test components, and Jerber's two directional component holdouts, were used in earlier research. No new inferential intervals are planned on these units.

**Round 1 planned.** Test whether keeping RNA as a skip connection removes the readout bottleneck at a known phase. Compare persistence, training-target mean, mean shift, direct RNA Ridge and kernel Ridge, and residual RNA Ridge and kernel Ridge. Regularization is fixed at 1 on the sum-loss scale. Use an RBF kernel with bandwidth equal to the median positive within-training squared distance of standardized rows. Center the Gram matrix and preserve the same expression output for all heads. Use only the prior paired populations and train folds, and retain component results.

**Independent time-tail admission planned.** Reserve public Waddington-OT GSE115943 raw UMI sample files at day 6.5 and day 7 as unscored targets until Round 5. Use the unchanged naming and conditions for paired C1/C2 samples between day 0 and 7. Fit normalization-panel selection with C1 day 0–6 already available to prior fit. Forecast both reserved times from day 6. C2 targets at 6.5 and 7 are new to this experiment. Review GEO/sample identity before calling the design independently replicated. It is a distinct public study with a single experimental context. Same-day sample labels are insufficient to claim independently randomized environments. Limit the takeaway to the specified time-series population means.

## 18:16 China time, after Round 1

Cuomo's residual KRR cut mean-shift RMSE from 0.25145 to 0.24493 on the complete-history panel. Both Jerber folds favored a direct RNA model. Direct KRR achieved 0.08630 against 0.11028 for mean shift in the small held-out component. Direct Ridge achieved 0.16112 against 0.18455 in the large component. A retained-current-state skip is a candidate under observed target phases, with value varying by evaluation unit.

**Round 2 planned after viewing Round 1.** Under strict time-tail censoring, model reference drift and within-phase offsets separately. Estimate current-stage offset shrinkage using the two history edges in Cuomo and the one in Jerber. Compare a common scalar, diagonal feature-specific correction toward the common scalar with a training-derived penalty, and residual KRR predicting offset rate. Compare each arm with the latest mean reference held fixed and with the latest slope reference term. Extrapolate the latest historical slope at actual elapsed-time ratio. Add each rate correction at the actual horizon. All fitting uses history strictly before the withheld target phase.

## 18:20 China time, after Round 2

The current-phase reference with scalar shrinkage improved Cuomo from 0.34479 to 0.33652. The diagonal and kernel corrections were slightly weaker. Both directions of deduplicated Jerber failed to show a practical improvement, and extrapolating the latest reference drift raised RMSE in all three folds. Jerber's latest drift could not be validated from an earlier pair of transitions because the data expose only two training stages.

**Round 3 planned after viewing Round 2.** Challenge reference extrapolation by testing agreement of successive historical change vectors. With at least two observed increments, model the next reference direction using one of three prespecified rules: persistence, train-only linear continuation, or linear continuation multiplied by the nonnegative cosine agreement of the last two directions. Also test a three-point exponentially saturating mean trajectory with one decay factor fitted across genes from the two observed increments, clipped to [0,1]. The forecasting unit remains the whole held-out population. Short histories lack the consistency check. Record gated drift and decay as unavailable and return persistence for the supported policy when fewer than two increments exist. Compare with scalar shrinkage at a fixed reference to determine whether adding these gates improves beyond the offset-only rule.

## 18:23 China time, after Round 3

Cuomo's last two reference increments have nonpositive alignment, so both gates reduce to zero reference drift. Jerber lacks the second increment to evaluate either gate. The agreement rule avoids the error from unchecked extrapolation. These development folds do not test whether a positive gate extrapolates well.

**Round 4 planned after viewing Round 3.** Test whether matched population history adds information to the current RNA reader when the target phase is known. Add separately centered kernels over prior RNA level or prior-to-current RNA change to the current kernel, using equal kernel weights and the same Ridge penalty. Compare current-only direct and source-residual heads, matched histories, and 128 within-component derangements with current input held fixed. Derange complete historical observations before constructing differences. These are whole-population means and this comparison cannot control raw cell budgets. Read the existing R3 equal-cell-budget result separately to assess whether an observed matched-history gain beats current-phase precision. Round 5's time-tail test stays at the time points reserved above.

## 18:25 China time, after Round 4

The added history-difference kernel improved the matched residual Cuomo reader only modestly, from 0.24493 to 0.24187. In Jerber the direct history-difference reader reached 0.08374 versus 0.08630 for current alone in the smaller test component, and 0.17345 versus 0.17423 in the larger. The strongest prior large-component RNA Ridge remained 0.16112. The decoy-history distributions and the prior Cuomo matched cell-budget result limit interpretation of these small matched gains.

**Round 5 planned after viewing Round 4 and before scoring any Waddington target.** In the previously reserved GSE115943 raw Dox study, use only C1 days 0–6 to select the 256 highest training detection-frequency gene IDs, normalize each cell by its full UMI library to CP10k and take log1p. Fit one horizon-specific direct and one residual RNA KRR reader using training time pairs. Score predictions of Day 6.5 and Day 7 separately in C1 and C2. Compare persistence, linear, cosine-gated and saturating continuation from the C1 historical reference. For an equal-cell test, compare pooling two disjoint Day 6 aliquots against adding a Day 5.5 history slope to Day 6. Use 256 cells per aliquot and eight predetermined sampling seeds. Target populations use all assayed cells. Match readout, seeds and Stage-6 current A across arms. Paired sample series share one study and the raw identities support sample-specific estimates, so use this replay to test unseen-time forecasts and summarize sample results individually. Replacing all Day 6.5 and Day 7 target means must leave all predictions exactly unchanged.

## 18:29 China time, after Round 5

Direct KRR beat pooled persistence on all four reserved forecasts. It also beat the residual KRR with the same inputs. Adding the measured prior-stage slope at an equal cell budget was worse than pooling current cells. The cosine gate limits the impact of the historical slope while continuing to worsen forecasts versus persistence.

**Round 6 planned after viewing Round 5.** Keep the same inputs, held targets and direct KRR model. Read the training-output mean with no query, and the future observation belonging to the closest permitted RNA training source, to check whether each prediction benefits from the learned state-dependent readout. Apply the same frozen KRR to the contemporaneous pooled RNA from the other sample series as a descriptive source swap. The effect of this swap need not separate biological state from measurements and series identity. Treat all Round 6 contrasts as exploratory because they were designed after target scores were seen.

## 18:32 China time, after Round 6

The direct KRR beat the training-output mean and nearest permitted training endpoint for all four series-and-horizon tests. Swapping the contemporaneous source series improved three of the four comparisons. Retain the direct RNA readout as the reference for these observed time forecasts. The combination of source-swap and equal-budget results leaves the incremental value of history and population-specific state unsupported for this evaluation. The selected reference heads and validation conditions are summarized in [REPORT.md](REPORT.md).

## 18:35 China time, after viewing Round 6

**Round 7 planned.** Compare direct RNA KRR with a time-only KRR using the same C1 historical training pairs, gene-expression targets, nominal horizon, and fixed regularization and median positive within-training squared-distance bandwidth rule. Supply the observed source day (Day 6) as the only time-only query input. This reuses the four held target means for scoring and is a post-exposure diagnostic. The no-RNA head can detect smooth stage dynamics but cannot distinguish the two contemporaneous query series. Retain the existing target-poison test and archive the same reporting units.

## 18:36 China time, after Round 7

The time-only reader beat persistence at both horizons in both sample series. RNA KRR was better at the half-day horizon by 0.01748 and 0.02384 RMSE in C1 and C2. Time-only KRR was better at the one-day horizon by 0.03331 and 0.03277. Retain both supervised baselines and report the horizon dependence. The source interchange result limits the half-day gain to stage-related RNA predictability in this experiment.
