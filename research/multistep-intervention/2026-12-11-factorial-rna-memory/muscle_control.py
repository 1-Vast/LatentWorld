"""Donor-held negative control for first-period bilateral RNA differences."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


INPUTS = ("before_first_training", "after_first_training", "acquired_difference", "before_retraining")


def load(initial, trajectory):
    with np.load(initial, allow_pickle=False) as a, np.load(trajectory, allow_pickle=False) as b:
        genes = a["gene"]
        np.testing.assert_array_equal(genes, b["gene"])
        data = {k: np.concatenate([a[k], b[k]]) for k in
                ("expression", "ok", "unit", "history", "visit", "physical_leg", "sample_id", "gsm", "source")}
    names = data["unit"].astype(int)
    donors = sorted(k for k in set(names) if sum(names == k) == 8)
    if donors != [4, 12, 16, 20]:
        raise ValueError(f"Complete bilateral trajectories differ from source audit: {donors}")
    index = np.empty((len(donors), 4, 2), dtype=int)
    for i, donor in enumerate(donors):
        for t, h in np.ndindex(4, 2):
            rows = np.flatnonzero((names == donor) & (data["visit"] == t + 1) & (data["history"] == h))
            if len(rows) != 1:
                raise ValueError((donor, t, h, rows))
            index[i, t, h] = rows.item()
            sample = str(donor) + ("T" if h else "U") + str(t + 1)
            assert data["sample_id"][rows.item()] == sample
        legs = data["physical_leg"][index[i]]
        assert np.all(legs == legs[:1]) and len(set(legs[0])) == 2
    assert np.all(data["source"][index[:, 1, 0]] == "GSE60833")
    assert np.all(data["source"][index[:, 1, 1]] == "GSE60590")
    return genes, np.asarray(donors), {k: v[index] for k, v in data.items()}


def fold(y, ok, train, test):
    eligible = ok[train].all(axis=(0, 1, 2)) & (y[train, 0].mean(axis=(0, 1)) > np.log(2))
    if not eligible.any():
        raise ValueError("No gene passed the training-only filter")
    axis = np.flatnonzero(eligible)
    values = y[..., axis]
    different = values[:, :, 1] - values[:, :, 0]
    truth = different[:, 3] - different[:, 2]
    inputs = np.stack([different[:, 0], different[:, 1], different[:, 1] - different[:, 0],
                       different[:, 2]], axis=1)
    ymean, xmean = truth[train].mean(0), inputs[train].mean(0)
    cx = inputs[train] - xmean
    cy = truth[train] - ymean
    numerator = (cx * cy[:, None]).sum(axis=(0, 2))
    denominator = (cx * cx).sum(axis=(0, 2))
    alpha = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    own = inputs[test] - xmean
    observed = ok[..., axis]
    mask = observed[test].all(axis=(1, 2))
    pred = dict(zero=np.broadcast_to(ymean, (len(test), len(axis))))
    for j, name in enumerate(INPUTS):
        pred[name + "_carry"] = ymean + own[:, j]
        pred[name + "_signed"] = ymean + alpha[j] * own[:, j]
    if len(test) == 2:
        # The partner contributes only up to visit 3. The recipient contributes its own truth.
        mask &= observed[test[::-1], :3].all(axis=(1, 2))
        for j, name in enumerate(INPUTS):
            pred[name + "_swap_signed"] = ymean + alpha[j] * own[::-1, j]
    if not mask.any(axis=1).all():
        raise ValueError("A donor has no common scorable gene")
    return dict(axis=axis, x_mean=xmean, y_mean=ymean, alpha=alpha, numerator=numerator,
                denominator=denominator, x_test=inputs[test], truth=truth[test], score_mask=mask), pred


def aggregate(rows):
    result = {}
    for model in sorted({r["model"] for r in rows}):
        matches = [r for r in rows if r["model"] == model]
        by_person = {}
        for d in sorted({r["held"] for r in matches}):
            person = [r for r in matches if r["held"] == d]
            by_person[str(d)] = dict(mse=float(np.mean([r["mse"] for r in person])),
                                     n_folds=len(person),
                                     n_scored=[r["n_scored"] for r in person])
        result[model] = dict(mse=np.mean([v["mse"] for v in by_person.values()]).item(),
                             per_donor=by_person)
    reference = result["zero"]["mse"]
    for value in result.values():
        value["skill_vs_training_mean"] = 1. - value["mse"] / reference if reference > 0 else None
    return result


def main(initial, trajectory, out):
    genes, donors, data = load(initial, trajectory)
    y = data["expression"].astype(np.float64)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "registry.npz", gene=genes, unit=donors, gsm=data["gsm"],
                        physical_leg=data["physical_leg"], source=data["source"],
                        sample_id=data["sample_id"], input_name=np.array(INPUTS))
    records = []
    result = dict(unit="Human donor; score genes equally within donor, average donor MSE equally.",
                  endpoint="F=(T4-U4)-(T3-U3), natural log1p author FPKM.",
                  estimand="Prediction relative to the training donors' mean F. Each input is centered by its own training mean. Zero returns mean F.",
                  caveat="Four donors with eight biopsies; the T2/U2 contrast is nested within GEO subseries. P2 includes retraining on both legs.",
                  axis="Training libraries passing the stated validity rule at all four bilateral visits; mean training T1/U1 > ln(2). All methods share one held-out scoring mask.",
                  swap="Leave two donors out, train on the other two, exchange the centered RNA input. The partner contributes no visit 4 values.",
                  unit_ids=donors.tolist(), scores={})
    for mode in ("author_value", "author_ok"):
        ok = np.isfinite(y)
        if mode == "author_ok":
            ok &= data["ok"]
        for size, kind in ((1, "leave_one"), (2, "leave_two")):
            subset = []
            for held in combinations(range(len(donors)), size):
                test = np.array(held)
                train = np.setdiff1d(np.arange(len(donors)), test)
                state, predictions = fold(y, ok, train, test)
                key = "_".join(map(str, donors[test]))
                np.savez_compressed(out / f"{mode}_{kind}_{key}.npz", **state, **predictions,
                                    training_donors=donors[train], test_donors=donors[test])
                for name, pred in predictions.items():
                    for i, donor in enumerate(donors[test]):
                        valid = state["score_mask"][i]
                        mse = np.mean((pred[i, valid] - state["truth"][i, valid])**2)
                        subset.append(dict(mode=mode, split=kind, fold=key, held=int(donor), model=name,
                                           eligible=len(state["axis"]), n_scored=int(valid.sum()), mse=float(mse)))
            result["scores"][mode + "_" + kind] = aggregate(subset)
            records.extend(subset)
    with (out / "unit_losses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.initial, args.trajectory, args.out)
