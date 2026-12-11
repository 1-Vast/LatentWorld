"""Run from the archived Busch experiment root with the released scorer on PYTHONPATH."""
import json
from pathlib import Path

import numpy as np

from data import busch, split
from src.drug.decision_evaluation import evaluate_decisions


def main():
    data = busch()
    train, held = split(data)
    reference = json.loads(Path("results/summary.json").read_text())
    receipt = {}
    with np.load("results/predictions.npz", allow_pickle=False) as forecasts:
        for tag, y, reps in (("primary", data.y, data.repy), ("dose_series", data.area, data.area_rep)):
            train_cases = [dict(unit=data.ids[i], case="menu", actions=data.acts,
                                observed=y[i].tolist()) for i in train]
            held_cases = []
            methods = ("measured", "predicted", "direct", "matched_measured_swap", "matched_predicted_swap", "zero")
            for i in held:
                prefix = f"{tag}_mixed_{data.ids[i]}_0_"
                np.testing.assert_allclose(forecasts[prefix+"common_truth"], y[i])
                held_cases.append(dict(unit=data.ids[i], case="menu", input_id="WM989 A6-G3",
                                       protocol=str(data.protocol[i]), actions=data.acts, observed=y[i].tolist(),
                                       predictions={m: forecasts[prefix+m].tolist() for m in methods},
                                       repeats=reps[i].T.tolist()))
            report = evaluate_decisions(dict(direction="maximize", unit_label="clone",
                                             outcome_unit="toxicity percentage points",
                                             train=train_cases, test=held_cases))
            checks = []
            for method, item in report["methods"].items():
                archived = reference[tag]["metrics"]["mixed"]["common" if method == "train_common" else method]
                checks.extend(abs(item["scores"][new] - archived[old])
                              for new, old in (("menu_regret", "regret"), ("menu_hit", "hit"),
                                               ("pair_regret", "pair_regret"), ("contrast_rmse", "branch")))
            repeat = report["repeat_reliability"]["scores"]
            checks.append(abs(repeat["cross_repeat_menu_regret"] - reference[tag]["replicate_crosschoice"]["regret"]))
            checks.append(abs(report["hindsight_floor"]["menu_regret"]
                              - reference[tag]["metrics"]["mixed"]["test_protocol_hindsight"]["regret"]))
            assert max(checks) < 1.e-9, (tag, max(checks))
            receipt[tag] = dict(held_units=report["test_units"], checks=len(checks),
                                max_difference=max(checks), repeat=repeat,
                                hindsight_floor=report["hindsight_floor"]["menu_regret"],
                                regret_changes={m: report["methods"][m]["matched_to_train_common"]["regret_changes"]
                                                for m in methods})
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
