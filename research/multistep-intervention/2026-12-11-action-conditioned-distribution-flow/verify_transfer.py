"""Independently re-score the stored cross-study RNA branch predictions."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm


def scores(forecast, actual):
    residual = forecast-actual
    signed = residual[:, :, 1] - residual[:, :, 0]
    return float(np.sqrt(np.mean((signed[:, 0]-signed[:, 1])**2))), float(np.sqrt(np.mean(signed**2)))


def verify(new_dir, old_dir):
    summary = json.loads((new_dir / "summary.json").read_text(encoding="utf-8"))
    with np.load(new_dir / "folds.npz", allow_pickle=False) as archive:
        prediction, truth, donor, pair = [archive[key] for key in ("pred", "truth", "held", "pair")]
        methods, budgets, labels = [archive[key].tolist() for key in ("methods","budgets","donors")]
        histories = archive["histories"].tolist()
    pairs = set(combinations([histories.index(name) for name in ("Th0","Th2","Th17","iTreg")],2))
    assert Counter((int(d),tuple(i)) for d,i in zip(donor,pair)) == {(d,p):1 for d in range(3) for p in pairs}
    maximum = 0.
    for k, budget in enumerate(budgets):
        for j, method in enumerate(methods):
            expected = summary["budgets"][budget][method]
            for selected, key in [(donor >= 0, expected["overall"])] + [(donor == d, expected["by_donor"][label])
                                                                      for d, label in enumerate(labels)]:
                check = scores(prediction[selected,k,j], truth[selected])
                residual = np.abs(np.array(check) - [key["double_rmse"],key["branch_rmse"]])
                maximum = max(maximum, float(np.max(residual)))
    prior_difference = 0.
    with np.load(old_dir / "folds.npz", allow_pickle=False) as old:
        for j, name in enumerate(old["methods"].tolist()):
            prior_difference = max(prior_difference, float(np.max(abs(old["pred"][:,:,j]-prediction[:,:,methods.index(name)]))))
    step_error = 0.
    for row in new_dir.glob("fold_*.npz"):
        with np.load(row, allow_pickle=False) as pack:
            hidden, taught = pack["pair"], pack["full"]
            assert not np.intersect1d(hidden, taught).size and int(pack["held_donor"]) not in pack["train_donors"]
            np.testing.assert_allclose(pack["source_state"].sum(-1), 1., atol=1e-12)
            for method in ("ordered_cross","ordered_endpoint_only"):
                for q,k in zip(pack[method+"_q"], pack[method]):
                    step_error = max(step_error, float(np.max(abs(expm(q/2) @ expm(q/2) - k))))
            for method in ("bounded_endpoint_step","full_endpoint_step"):
                np.testing.assert_allclose(pack[method].sum(-1), 1., atol=1e-12)
                assert np.min(pack[method]) >= -1e-10
    assert maximum < 1e-12 and prior_difference < 1e-10 and step_error < 1e-10
    return {"folds": len(donor), "maximum_score_error": maximum, "previous_forecast_reproduction": prior_difference,
            "same_action_half_step_replay": step_error}


if __name__ == "__main__":
    base = Path(sys.argv[1])
    comparisons = (("transfer_final","transfer_matched"), ("transfer_batch1_final","transfer_batch1"),
                   *((f"transfer_final_{pair}",f"transfer_{pair}") for pair in ("D1_D3","D1_D4","D3_D4")))
    report = {a:verify(base/a, base/b) for a,b in comparisons}
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2) + "\n", encoding="utf-8")
