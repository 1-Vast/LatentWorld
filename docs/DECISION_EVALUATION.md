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
