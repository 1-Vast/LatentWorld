"""Verify saved states, predictions, and scores for matched sister branches."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from barcode_state import ACTIONS


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-11)
    return float(abs(actual-expected).max())


def score(d, method, view):
    residual = d["pred_"+method]-d["truth_"+view]
    return float(np.mean((residual-residual.mean())**2))


def run(root):
    report_path = root/"scores.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = defaultdict(list)
    max_replay = replays = score_count = 0
    sample_counts = {}
    for p, prefix in enumerate(ACTIONS):
        for fold in range(5):
            with np.load(root/"frozen"/prefix/f"fold_{fold}.npz", allow_pickle=False) as fit:
                assert prefix.lower() not in fit["prefix_names"]
                assert all(not route.startswith(prefix.lower()+"to") for route in fit["train_route"])
                path = sorted((root/"folds").glob(f"*_{p}_{fold}_?_?.npz"))
                for filename in path:
                    scope, mode, _, _, a, b = filename.stem.split("_")
                    assert scope == "held"
                    scope += "_"+mode
                    pair = ACTIONS[int(a)]+"__"+ACTIONS[int(b)]
                    with np.load(filename, allow_pickle=False) as d:
                        assert not set(d["clones"])&set(d["train_clones"])
                        if scope == "held_prefix":
                            assert prefix.lower() not in d["train_prefixes"]
                        n = len(d["clones"])
                        assert (d["joint_swap"] != np.arange(n)).all()
                        np.testing.assert_array_equal(np.sort(d["joint_swap"]), np.arange(n))
                        sample_counts[scope, prefix, pair] = sample_counts.get((scope, prefix, pair), 0)+n
                        null = d["null"]
                        extra = d["correction"]
                        frozen_state = d["pred_state"]
                        for label, calc in (
                            ("swapped_null", d["swap_design"]@d["coef_state_plus_null"]),
                            ("joint_swapped_null", d["joint_design"]@d["coef_state_plus_null"]),
                            ("fixed_state_plus_null", frozen_state+null@extra),
                            ("fixed_state_swapped_null", frozen_state+null[d["joint_swap"]]@extra),
                        ):
                            max_replay = max(max_replay, check(calc, d["pred_"+label]))
                            replays += 1
                        for method in d["penalty_names"]:
                            max_replay = max(max_replay, check(d["input_"+method]@d["coef_"+method],
                                                               d["pred_"+method]))
                            replays += 1
                        for a_or_b, suffix in zip(("a", "b"), pair.split("__")):
                            arm = suffix.lower()
                            physical = d["state"]*fit["branch_"+arm+"_rho"]+fit["branch_"+arm+"_shift"]
                            max_replay = max(max_replay, check(physical, d["end_"+a_or_b]))
                            replays += 1
                        for view in ("pooled", "primary", "remainder", "pooled_pc5"):
                            truth = d["truth_"+view]
                            if np.isfinite(truth).all():
                                for k in d.files:
                                    if k.startswith("pred_"):
                                        m = k.removeprefix("pred_")
                                        records[scope, view, prefix, pair, m].append((score(d, m, view), n))
    reduced = {}
    for (scope, view, prefix, pair, m), rows in records.items():
        num, denom = sum(ms*n for ms, n in rows), sum(n for _, n in rows)
        rmse = np.sqrt(num/denom)
        key = f"{scope}/{view}/{prefix}"
        check(rmse, report["scores"][key]["by_pair"][prefix+"/"+pair][m])
        reduced.setdefault((scope, view, m), []).append(num/denom)
        score_count += 1
    for (scope, view, m), vals in reduced.items():
        check(np.sqrt(np.mean(vals)), report["scores"][f"{scope}/{view}/all"]["totals"][m])
        score_count += 1
    assert {m[0] for m in records} == {"held_clone", "held_prefix"}
    return dict(saved_predictions_replayed=replays, score_entries_replayed=score_count,
                max_replay_error=max_replay, input_score_sha256=sha256(report_path.read_bytes()).hexdigest(),
                matched_test_counts={"/".join(k): n for k, n in sample_counts.items()})


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
