# Evaluating choices against functional outcomes

`lcwm evaluate-decisions --data decisions.json --out scores.json` compares frozen predictions to functional measurements. Supply all predictions in the same units and direction as the observed outcome. For example, use `minimize` for growth and `maximize` for growth inhibition. Use separate panels for different outcome scales, assays or folds. This command scores predictions offline; the existing `screen` command ranks candidates for a specified RNA expression goal.

```json
{
  "unit_label": "independent culture",
  "outcome_unit": "normalized growth",
  "direction": "minimize",
  "train": [
    {"unit": "train-1", "case": "menu", "actions": ["A", "B"], "observed": [0.6, 0.7]}
  ],
  "test": [
    {"unit": "held-1", "case": "menu", "actions": ["A", "B"], "observed": [0.8, 0.5],
     "input_id": "shared-parent-RNA", "protocol": "same-first-action-and-timing",
     "predictions": {"open": [0.6, 0.7], "direct": [0.7, 0.6]},
     "repeats": [[0.78, 0.52], [0.82, 0.48]]},
    {"unit": "held-2", "case": "menu", "actions": ["A", "B"], "observed": [0.3, 0.6],
     "input_id": "shared-parent-RNA", "protocol": "same-first-action-and-timing",
     "predictions": {"open": [0.6, 0.7], "direct": [0.7, 0.6]}}
  ]
}
```

## Independent units and inputs

One test row is one decision case with a predeclared menu. Report an entire matched panel once. A clone with all actions measured in parallel can be one unit. When each well experiences only one path, form comparable arm estimates within a plate or culture and use the appropriate independent unit. A held-out well does not have measured outcomes for its unrealized paths. Technical repeats and multiple candidate pairs share their original unit.

The `unit` and `case` strings identify observations. Each pair must be unique within a split; training and test units must be disjoint. Use a unit's measured outcomes for its assigned split only. For `input_id`, provide a verified signature of **all pre-decision source information available to the policy**. Use `protocol` to identify the first segment, decision time and planned timing shared by the actions. Record dose, event and future exposure in each action label as needed to disambiguate candidates. A post-treatment clone label or an endpoint-derived cluster would give fictitious distinguishing information. The scorer relies on the caller's verified input equivalence; it cannot infer equivalence from names or similar RNA profiles.

Within a row, vectors follow the listed actions. For an ensemble used as a single predictor, supply its final combined score vector. For a wrong-middle control with multiple admissible replacements, supply one full vector per replacement; the evaluator scores each and averages within the case. `repeats` optionally supplies separate measured vectors for identically indexed technical repeats across all actions. Use comparable repeat labels and supply `observed` as the predeclared primary measurement or aggregate.

## Scores and coverage

- `train_common` estimates each action's measured outcome in the optional `common_context` (default `all`) exclusively from training units. Cases are averaged within a unit before units are averaged. Set this field on both splits when the reference depends on a known assay context available at decision time. `common_prediction` exposes the frozen reference in original measurement units and in the canonical action order listed with each result.
- `menu_regret` is the observed utility shortfall from the best available candidate. `menu_hit` measures selection of an observed optimum. Predicted ties split choices equally. `pair_regret` averages the shortfall for every two-action choice; `contrast_rmse` scores the error in measured and predicted pair differences. Each case receives one weight within its unit and each unit one weight overall. The absolute tolerance for ties is `1e-9` outcome units.
- `hindsight_floor.menu_regret` uses held-out outcomes only for scoring. Among cases sharing the exact input, first protocol, visible context and action set, it finds the best single action in hindsight. It uses the same unit and case weights as menu regret. Each method reports its floor on its own coverage. Singleton groups can always reach zero in hindsight; see `groups_with_multiple_units`. A measured-middle method may use an additional observation unavailable to an origin-only policy. The origin-only floor then describes the origin-only information set.
- `repeat_reliability` reports the probability that two independently tie-broken repeat winners are the same action, averaged over distinct complete repeat pairs within a case and then over units. This describes measurement repeatability on the supplied menu.
- `matched_to_train_common.regret_changes` reports how much menu regret the method removes and how much it adds. For each matched case, split the difference between common and method regret into its positive and negative parts, then average with the same unit weights. Subtracting `regret_added` from `regret_reduced` gives the net gain. Equal mean regrets can conceal different decisions with material gains and losses.
- `repeat_reliability.scores.cross_repeat_menu_regret` selects a winning action on one technical repeat and measures its regret on another. Every ordered pair of distinct complete repeats counts equally within a case. Tied winners split their weight. The score is in the original outcome units and distinguishes harmless rank reversals from costly ones.
- Use JSON `null` for missing values. Incomplete measured menus, incomplete method predictions, and menus with missing training reference for any candidate are excluded from their corresponding scores without changing the menu. Empty coverage yields `null` scores. The report gives per-case coverage, each method's matched comparison to `train_common`, and the intersection shared by all methods. Use matched coverage for model comparisons. Keep held-out panels with incompatible candidate menus or measurements distinct.

## Comparing the same six methods on RNA

`lcwm evaluate-rollout` reports `all_methods_matched` under both `measured_restart_control.endpoints` and `measured_restart_control.last_action_after_shared_measured_state` for each horizon after the first. Each table scores open rollout, direct prediction, skipping the first specific update, swapping predicted changes, measured restart and swapping measured states on the same recipients and full shared gene panel. The two swap controls use their own eligible independent donors. A natural trajectory can contribute an endpoint with no measured alternative action. Check the group and case counts before interpreting an RMSE.

## Repeat-supported reversals and tail loss

For a pair held out together, the following optional top-level fields select two diagnostics. Each case reference identifies a test row by `[unit, case]`.

```json
{
  "reversal_pairs": [[["held-1", "menu"], ["held-2", "menu"]]],
  "severe_regret_threshold": 0.25
}
```

Declare pairs before scoring. Use one fold, assay, units of outcome and information budget per panel. Both rows of each pair must have the same first protocol, visible common context and set of actions, including dose. Keep third-culture functional measurements and menus with selectable doses in separate panels. For a repeat-supported pair, each group needs a unique winner on its observed full menu and the same winner on every supplied repeat (at least two complete repeats), with a different winner in the other group. The example above with only one repeated case therefore has zero qualifying pairs. Record when repeats share the same plate. Counts of pairs sharing lineages should be accompanied by the count of distinct units.

The `reversal_pairs` output reports exclusions, winners, and three success counts for each method. `contrast_direction_correct` asks whether the predicted advantage of the left group's preferred action over the right group's preferred action is greater on the left. `strict_reversals` requires the predicted advantage to be positive on the left and negative on the right. `both_menu_winners` additionally requires both actions to be unique predicted winners across their full menus. Ties earn no strict success. Each method reports its scored pair count. `all_methods_matched` uses the intersection of all methods including the training reference. Supply one score vector per case and method for this joint diagnostic. If a swap control has multiple realizations, evaluate each specified joint swap separately; marginal lists of replacements do not identify a joint swap.

The reported reversal `units` counts distinct populations across all repeat-supported pairs. For a method with missing scores, use its scored records to identify the populations represented in its denominator.

`decision_risk` uses the common complete coverage of all methods, equal weights for independent units and equal weights for cases within each unit. Each alternative prediction draw gets equal weight, as does each tied choice within a draw. The tail is the mean realized menu regret over the worst 20% of this probability mass, splitting a boundary weight if necessary. It also reports the maximum regret among choices the policy makes, the mean regret and the probability of a regret **strictly greater** than the supplied threshold in the original outcome units. For a stage-balanced or fold-balanced study, reproduce that weighting explicitly before comparing absolute risk estimates. A measured restart has additional decision-time information. Compare to a direct predictor with access to the same measurements, and report an origin-only direct baseline separately.
