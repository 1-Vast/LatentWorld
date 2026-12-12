# EKAR shared-cut test of frozen G

This secondary protocol precedes scoring G on this task. The three acquisition days and both doses have been studied in earlier project experiments. The question is whether a single predicted population state can support two distinct continuations with useful accuracy on held wells. The test cannot identify either counterfactual for an individual cell.

## Population and clock

Use the existing [MCF10A panels](../../../multistep-intervention/2026-12-11-branch-predictive-flow/SOURCES.md) from the [released study](https://doi.org/10.1038/s41467-025-58348-7) and [source archive](https://doi.org/10.6084/m9.figshare.27047617.v1). EGF begins at 3 h, and the assigned continuation or inhibitor condition begins at 15 h. Each row of a transition represents one physical plate and well. The upstream registration and tracking filters and early plate controls remain part of the observation process.

Frames are zero-based, six minutes apart. Block j averages five frames from 34 + 5j through 38 + 5j. Include tracks finite throughout frames 34–148. A post-cut block uses the eligible tracks with all five measurements in that block. Report actual missing tracks and frames by arm and day. Keep the cohort independent of suffix availability. Changing coverage can change a well mean. A well with no observations for a required block makes the specified balanced panel unavailable.

The three coordinates at j are well means for blocks j−2, j−1 and j. Use the latest coordinate as the readout. The main blind prefix runs 20→21→22, starting with frames 124–138. The long sensitivity check runs 2→22 in twenty steps, starting with frames 34–48. Eligibility uses tracking through frame 148 even though the blind model receives signal values only through its origin. This is a retrospective test conditional on prefix coverage.

The cut ends at frame 148. Eight half-hour steps cover 149–188. Score blocks 24, 26 and 30, covering 154–158, 164–168 and 184–188. The labels +1, +2 and +4 h measure separation from the last cut block. Relative to frame 149 the last frames are 54, 114 and 234 minutes later. The order of exposure and treatment at frame 149 is unresolved.

## Split and state

For each held plate day prepare all references exclusively from the other two 10 ng/ml days. Test both 10 ng/ml and 1 ng/ml on that same held day. The latter tests a dose change with no low-dose support. The two measurements of a day are paired. There are three day units, with overlapping training sets.

Load `models/population_none.pt` through `PairedPopulationTransition` without changing weights. Pool all support wells before the cut. After the cut use only paired support wells in the requested arm. At the first outgoing edge use the same pooled source reference for both arms. Later references follow their arm. Support rows are equally weighted wells. Serialize one predicted cut per dose, day and origin. Pass that restored state to both branches. Require identical trajectories under reversed evaluation order and an unchanged cut, including both seed-wise tensors and the reference.

Compare the blind rollout with history cleared, both centered coordinates cleared, and the entire state cyclically moved by one well in sorted plate and well order within the same day and dose. The swap checks sensitivity to assignment and can change arm weights. Separately replace the visible state with measured blocks 20–22, with and without retaining history. These two updates use extra observations.

Blind controls include a single supported G edge to each endpoint, a direct standardized ridge with penalty 0.01, the reference arm mean, and persistence at the last available level. Direct G uses the pooled origin reference and a pooled one-edge predicted cut. Ridge and mean predict levels and changes separately, with equal training-day weight within each arm and equal well weight within day. Persistence predicts zero change.

## Scoring and limits

The primary outcomes are factual well-level RMSE and shared-mixture contrast RMSE for change since block 22. Each rollout subtracts its own cut readout. Observations subtract the measured cut. Absolute level errors and errors of arm means are secondary. For each day, average squared factual errors within each assigned arm over wells, then equally across arms. Compare the observed difference of arm means (inhibit minus continue) with the predicted arm difference evaluated on the same starting mixture, giving each assigned arm half the mass and dividing it equally among its wells. Take square roots after equal weighting of days and selected horizons. Keep doses, prefix lengths, individual days and horizons visible.

Evidence for a useful carried state requires gains over direct, mean, persistence and state controls on both primary outcomes, with day-level consistency inspected. Report measured restarts separately. A change in mixed-arm error alone cannot establish state specificity, treatment benefit or a clinical decision. Archive predictions, prefix trajectories and serialized cuts under `studies/ekar_cut`. Only aggregates, missingness, checks and hashes enter `evidence/ekar_cut.csv` and `evidence/ekar_cut.json`.
