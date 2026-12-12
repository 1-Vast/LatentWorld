# Shared population states under changes in scheduled conditions

This exploratory plan precedes scores for G and H here. It reuses the
[functional registration](../../../multistep-intervention/2026-12-11-state-feedback/FUNCTIONAL_PROTOCOL.md),
[script](../../../multistep-intervention/2026-12-11-state-feedback/functional_feedback.py),
[input hashes](../../../multistep-intervention/2026-12-11-state-feedback/functional_remote_inputs.sha256)
and [duplicate audit](../../../second-action-decisions/2026-12-04-second-core/drug/ecology/REPORT.md).
The experiments and earlier comparator scores are known to the project.
The question is whether a saved state supports alternative measured
continuations after training only on constant conditions.

## Information budget

Use the three existing panels of calibrated two-channel counts and areas.
Retain the original removal of duplicated schedules in both affected panels.
For each panel hold out one of three initial mixture indices in turn.
Estimate every local parameter using the other two indices and the eight
constant conditions only. Hold out every varying schedule at every mixture
from fitting. The only held input at time zero is the same reference as in
the earlier experiment, the log of each channel's arithmetic mean count
across the eight constant conditions at that mixture. The original direct
control also receives the nominal mixture index. No model fits area.

Use days 0, 4, 7, 11, 14, 18, 21, 25 and 28. Each weekly condition covers
two observed intervals. Fit a separate supported edge for each condition
and interval on two paired log-count rows. The new rollout receives one
current condition at a time. The day-14 prefix function receives only
the first four intervals. Save its entire trace once per distinct prefix
and fold. Restore the same file separately for every continuation. Repeat
in reverse order and check exact equality and an unchanged digest. Execute
all blind schedules within a fold before reading changing-route outcomes.
For the 30 original menus also restart all branches from the common log
of arithmetic mean day-14 channel counts across sister schedules. Report
this greater observation budget separately.

## Transfer and controls

G uses the frozen three-seed controller trained on the nine development
panels, with time in hours. Preserve each seed's absolute log counts and
history through the switch. A visible coordinate in frame (m,s) represents
m + s v, and history represents the displacement s h. In the next frame
(n,t) use (m + s v − n) / t and s h / t. This displacement convention
is a modeling choice. History has no independently measured location.
Only the visible seed means are averaged for scoring. G_clear zeroes the
history at each switch.

H uses the [fixed marginal estimator](uncertain-card.md) in log-count
units. At interval j under condition a center v at its constant training
mean at j. Center h at the mean of its constant training means over all
earlier sample indices, using the population trajectories of that same
condition. Return both means to absolute coordinates after each step.
Translation leaves p, c and r unchanged. This applies the condition's
operator to the predicted state without assuming that the past conditions
matched that operator. H_clear zeroes the centered history, its variance
and cross-covariance once on entry to a different condition. H_memoryless
refits every interval without a history regressor. H_point retains H's
weights and evaluates the kernel at the visible mean. H's log-count means
are read directly, with no log-normal adjustment.

In the measured setting G overwrites each visible seed and retains history.
H overwrites v, sets p and c to zero, and leaves h and r unchanged. This
partial overwrite does not recondition the historical distribution.
G_restart discards history. H_restart refits the constant-condition suffix
using only past stages since day 14, starting from a point observation.

The original direct baseline linearly interpolates or extrapolates each
constant-condition log increment in the nominal mixture index. The age
baseline integrates its fitted affine age-dependent rate. Check both
trajectories, the measured direct suffix and the original summary metrics
against the archived results. Keep earlier feedback and uniform-choice
comparators on their original menus.

For a second direct comparison build two synthetic reference paths. Start
each at its own training mixture's reference. At each interval add that
mixture's observed constant-condition log increment for the condition and
culture age in the path. Fit G_direct and H_direct as one edge from those
two starting rows to each synthetic destination, with the same estimator
and actual elapsed interval. For measured continuations use the synthetic
day-14 rows as support origins and the actual common cut as query. These
direct controls have access to the same constant training trajectories.
They assume additive increments and have no measured switching labels.

## Outcomes and limits

Use log total count and the second channel's fraction of total count at
every readout. Report blind cut errors against the measured shared cut
and individual sister measurements. On each original menu report errors
in day-14 to day-28 log total change and all pairwise differences in that
change. Include terminal composition. As in the earlier work, evaluate
the real log growth from day 0 under the minimum predicted terminal log
total. Regret is the excess over the menu's lowest measured log growth.
Repeat the same evaluation using observed area growth, without selecting
again. Average ties within 1e−10. Weight menus equally and report each
panel separately. Score eligible pairs of time-reversed schedules on
the observed difference of full log growth, ordering and regret. Record
coverage of all eligible varying schedules separately from these subsets.

The main test is whether open-loop G or H improves both suffix change and
branch error relative to direct and age, and also reduces count and area
regret. Check the corresponding direct estimator and history controls
before attributing any gain to state transport. H must improve on H_point
to support the uncertainty mechanism. Measured updates cannot rescue a
failed blind endpoint. Two support mixtures cannot identify the response
to a switch. These comparisons test extrapolation hypotheses in previously
studied cultures from two parental lines. Sister wells, menu entries and
mixture folds are dependent. No individual counterfactual is observed.
The experiment provides no clinical or treatment recommendation.

Run `python spheroid_branch.py` from EM12. Detailed states, fitted
quantities and predictions stay in `studies/spheroid`. Only aggregates,
coverage and integrity information are written to `evidence/sph_*`.
