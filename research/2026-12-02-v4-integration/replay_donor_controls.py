"""Replay branch statistics on the measured donor arms and frozen trial predictions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from trials import ARMS, DONORS, EXPECTED, PAIRS, sha, splits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.world.trajectory_evaluation import _branch_scores


def contrasts(arms):
    return np.stack([arms[:, a] - arms[:, b] for a, b in PAIRS], axis=1)


def centered_arms(differences):
    # For four arms with sum zero, arm a is sum_b (arm a - arm b) / 4.
    positions = np.zeros((len(differences), len(ARMS), differences.shape[-1]))
    for k, (left, right) in enumerate(PAIRS):
        positions[:, left] += differences[:, k] / len(ARMS)
        positions[:, right] -= differences[:, k] / len(ARMS)
    np.testing.assert_allclose(contrasts(positions), differences, atol=2e-9, rtol=0,
                               err_msg="Frozen contrasts are inconsistent with four arm coordinates")
    return positions


def records(ids, arms, stage=None, direct=None):
    rows = []
    for i, donor in enumerate(ids):
        donor = str(donor)
        for j, arm in enumerate(ARMS):
            sample = donor + "/" + arm
            row = dict(group=donor, start_id=donor, start_signature=donor, prestep_id=None,
                       target_id=sample, trajectory=sample, origin_clock=(), durations=(24., 24.),
                       backgrounds=("GSE100521", "GSE100521"), schedule=("LPS", arm),
                       context=(donor.startswith("C"),), panel=np.isfinite(arms[i, j]), truth=arms[i, j])
            if stage is not None:
                row.update(prediction=stage[i, j], direct_vector=direct[i, j], direct=True)
            rows.append(row)
    return rows


def replay(donors, output):
    if sha(donors) != EXPECTED["donor"]:
        raise ValueError("Donor archive differs from the frozen trials input")
    with np.load(donors, allow_pickle=False) as d:
        ids, probes = np.unique(d["donor"]), d["probe"]
        samples = dict(zip(zip(d["donor"], d["action"]), d["x"].astype(float)))
        if len(samples) != len(d["x"]):
            raise ValueError("Ambiguous donor/action sample")
        arms = np.array([[samples[donor, arm] for arm in ARMS] for donor in ids])
    outer = splits(ids, np.char.startswith(ids, "C"), 3, "v4-outer")
    observed = contrasts(arms)
    folds, unit_scores = [], {}
    for f in range(3):
        initial, final, held = outer == (f+2) % 3, outer != f, outer == f
        panel = np.argsort(-observed[initial].var(0).mean(0), kind="stable")[:256]
        x = arms[:, :, panel]
        with np.load(output / f"donor-fold{f}" / "test.npz", allow_pickle=False) as test:
            np.testing.assert_array_equal(test["ids"], ids[held])
            np.testing.assert_array_equal(test["genes"], probes[panel])
            y = contrasts(x[held])
            np.testing.assert_allclose(y, test["y"], atol=2e-9, rtol=0)
            mean = contrasts(x[final]).mean(0)
            np.testing.assert_allclose(np.broadcast_to(mean, y.shape), test["mean"], atol=2e-9, rtol=0)
            stage, direct = centered_arms(test["stage"]), centered_arms(test["direct"])
            # The frozen head consumes only the trial's predicted cohort proxy.
            # Giving it the other donor's input gives that donor's arm coordinate.
            scores = _branch_scores(records(ids[held], x[held], stage, direct), records(ids[final], x[final]),
                                    lambda recipient, donor: donor["prediction"])
            stats = scores["last_action_after_shared_prefix"]
            assert stats["groups"] == 4 and stats["pairs"] == 24 and stats["shared_recorded_prestep_pairs"] == 0
            assert stats["controls"]["measured_restart"]["pairs"] == 0
            wrong = np.nanmean(test["wrong_stage_loss"], axis=1)
            expected = dict(mean=np.sqrt(np.square(y-mean).mean(-1)).mean(1),
                            stage=np.sqrt(np.square(y-test["stage"]).mean(-1)).mean(1),
                            direct=np.sqrt(np.square(y-test["direct"]).mean(-1)).mean(1), swap=wrong)
            for i, donor in enumerate(ids[held]):
                rows = [r for r in scores["residual"]["rows"] if r["group"] == donor]
                assert len(rows) == 6 and all(r["shared_prefix_steps"] == 1 and r["supported_genes"] == 256 and
                                               r["training_groups"] == 8 and r["swap_groups"] == 1 for r in rows)
                metrics = {label: float(np.mean([r[field] for r in rows])) for label, field in
                           (("mean","observed_residual_rms"),("stage","open"),("direct","direct"),("swap","predicted_state_swap"))}
                for label, value in metrics.items():
                    np.testing.assert_allclose(value, expected[label][i], atol=2e-9, rtol=0)
                if donor in unit_scores:
                    raise ValueError("Donor scored in more than one outer fold")
                unit_scores[str(donor)] = metrics
            folds.append(dict(fold=f, training=ids[final].tolist(), held=ids[held].tolist(), controls=stats))
    assert len(unit_scores) == 12
    return dict(input_sha256=sha(donors), source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100521",
                protocol_source="https://pmc.ncbi.nlm.nih.gov/articles/PMC6451869/",
                scope="Statistical layer only. Donor ID and common LPS protocol identify the matching origin. "
                      "The archive contains four measured terminal arms per donor. Both documented treatment "
                      "intervals are 24 h. No source or prestep RNA is supplied, and no measured restart is scored.",
                predictions="Frozen v4 trial contrast heads. Predicted arm coordinates have zero four-arm mean. "
                            "Every original signed contrast is verified. Stage is the predicted terminal-response "
                            "proxy from cohort; swap substitutes the other same-cohort donor's proxy.",
                units=12, pairs=72, folds=folds, by_donor=unit_scores,
                group_macro_rmse={key: float(np.mean([s[key] for s in unit_scores.values()]))
                                 for key in ("mean","stage","direct","swap")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", type=Path, default=DONORS)
    parser.add_argument("--trials", type=Path, required=True, help="Output directory of trials.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.donors, args.trials)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(result["group_macro_rmse"]))
