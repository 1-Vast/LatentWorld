# What did the confluence forecasts establish?

**The registered decision test failed.** At hour 142, the sequential transfer, one-jump direct rule and explicit history label made the same four choices. All four missed the observed minimum. The shared action benchmark equalled or beat transfer on mean regret in both directions. Values below are confluence percentage points from the [blind scores](../evidence/sequence_scores.csv) under the [registered test](../evidence/sequence-plan.md).

| Held line | Observed best after V and P | Transfer picks after V and P | Transfer / direct level RMSE | Transfer / direct change RMSE | Transfer / common regret |
|---|---|---|---:|---:|---:|
| MiaPaCa2 | GDC, GDC | pp242, LY29004 | 18.42 / 18.98 | 12.05 / 12.74 | 21.11 / 18.33 |
| HPAF | LY29004, LY29004 | GDC, GDC | 12.79 / 9.62 | 16.73 / 11.18 | 6.86 / 6.86 |

The [observed menus](../evidence/sequence_probes.csv) contain one and two pairwise rank reversals between histories, respectively. Neither changes the winner. Providing the measured reference prefixes left all transfer choices unchanged. With the full reference library, choosing the best available vehicle-history suffix already had zero regret on both held P menus. That stronger budget cannot validate a strict decision gain here.

## Questions for an independent reviewer

**What new information entered the cut?** The [blind predictor](../schedule_sequence.py) takes one target-line scalar, the mean starting confluence of two controls. Given the source curves and assigned history, the entire cut is a deterministic function of that scalar. The [history weights](../evidence/sequence_checked.json) were (0, 0.855) and (0.168, 1). Exchanging them simultaneously breaks the association with the known first action. The increase in error demonstrates sensitivity to this association. The label control matched every choice. The exact product formula also reproduces progressive transfer. The table's `direct` comparator uses a different single-jump slope.

**Could the measured branches already differ?** Before the switch, same-history groups differed from their controls by 4.90 and 3.40 points RMS. Even a measured reference cut missed the corresponding branch cuts by 12.84 and 7.64 points RMS. The scoring code uses changes since each forecast's own cut for `double_rmse`. Compare this with the observed `post_cut_double_rms`, which gives the zero-interaction error. Transfer lost this comparison in both lines, 21.47 versus 19.50 and 25.07 versus 14.25. Parallel culture means cannot recover same-well changes or replicate uncertainty.

**Was order isolated?** At 120 hours in [Figure 6c](../evidence/sequence_order.csv), the observed forward-minus-reverse differences were −30.63 and −34.60. Missing V→PU leaves the adjusted effects in [−83.07, 16.93] and [−83.94, 16.06]. Both include zero. Their Tb-minus-LY contrast is 0.865 only under a common missing control. It was already −33.55 at the nominal switch. A causal interaction estimate would require more than these aggregate comparisons.

I found no target leakage or scoring defect in the reviewed implementation. The [reproduction record](../evidence/sequence_reproduction.json) covers computational agreement. The two line directions reuse the same study.

## Two independent sources worth checking

* [Peyre et al., Molecular Systems Biology, 2025](https://link.springer.com/article/10.1038/s44320-025-00150-0) report a shared first condition followed by repetition or switching in human HeLa-RIPK3 cells. [Figure 5 source archive](https://static-content.springer.com/esm/art%3A10.1038%2Fs44320-025-00150-0/MediaObjects/44320_2025_150_MOESM6_ESM.zip) and [BioStudies record](https://www.ebi.ac.uk/biostudies/sourcedata/studies/S-SCDT-10_1038-S44320-025-00150-0) identify the experimental data. Figure 5B uses separate dishes at successive times, and 5C summarizes at least three experiments. Seek replicate-level density changes and keep experiments intact. Figure EV5 describes reciprocal HT-29 schedules. Their numerical availability in the archive remains unverified. Exclude the simulation panels.
* A [2025 Nature Communications study](https://doi.org/10.1038/s41467-025-62837-0) supplies human U2OS signaling trajectories. The authors' [experimental file](https://github.com/recleelab/D2FCSquared/blob/main/Data/ExpData.mat) and [reader](https://github.com/recleelab/D2FCSquared/blob/main/Functions/GetMeanNuclearRelAExpData.m) identify measured `RelA_FC` across nine conditions. The single and repeated two-minute conditions share their first pulse. Hold out the suffix contrast, mask later upstream signals and score subsequent measured responses. Exclude curve-fit coefficients and simulations. Verify acquisition groups before treating cells as independent. This tests a signaling forecast, with no independent viability outcome.

These are public attachment leads. No files were downloaded or scored in this review. Neither source yet establishes a large randomized reciprocal panel with linked midpoints and biological replication.
