"""Refit the fixed shallow-schedule models with matched measured branch differences."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from serial_flow import (balance, direct_features, evaluate, evolve, fit_ridge, flow_features,
                         load, training_set)


def menus(cultures):
    out = []
    for plate in sorted({c.plate for c in cultures}):
        well = [c for c in cultures if c.plate == plate]
        schedules = {c.pulse for c in well if len(c.pulse) == 2 and c.pulse[-1][0] + 48 <= 360}
        for schedule in sorted(schedules):
            decision = schedule[-1][0]
            control = []
            for c in well:
                if not c.pulse or c.pulse[:1] != schedule[:1]:
                    continue
                endpoint = c.time[np.argmin(abs(c.time-decision-48.))]
                if len(c.pulse) == 1 or c.pulse[1][0] > endpoint:
                    control.append(c)
            arms = [control, [c for c in well if c.pulse == schedule]]
            if any(not a for a in arms):
                continue
            rows = []
            for index, group in enumerate(arms):
                for c in group:
                    k = np.searchsorted(c.time, decision, "left") - 1
                    p = np.argmin(abs(c.time - decision - 48.))
                    if not (0 < decision - c.time[k] <= 9 and abs(c.time[p] - decision - 48.) <= 5):
                        raise ValueError(f"No supported image for {plate} at {decision}")
                    rows.append((c, index, c.time[[k, p]], c.count[p] - c.count[k]))
            if len({tuple(r[2]) for r in rows}) != 1:
                raise ValueError(f"Arm clocks differ for {plate} at {decision}")
            observed = (np.mean([r[3] for r in rows if r[1] == 1]) -
                        np.mean([r[3] for r in rows if r[1] == 0]))
            out.append(dict(plate=plate, decision=float(decision), rows=rows,
                            on=schedule, actual=float(observed), counts=[len(z) for z in arms]))
    if not out:
        raise ValueError("No measured matched training branch is supported")
    return out


def run(args):
    data = load(args.dataset)
    train, test = ([c for c in data if c.split == tag] for tag in ("train", "test"))
    declared = json.loads(args.manifest.read_text(encoding="utf-8"))
    original = json.loads(args.prior.read_text(encoding="utf-8"))
    models, lines = original["models"], original["lines"]
    for model in models.values():
        model["coef"] = np.asarray(model["coef"])
    branches = menus(train)
    fit_receipts = {}
    for name in ("memoryless", "linear", "mode", "feedback", "direct_open"):
        m = models[name]
        cfg = m["config"]

        def features(c, t, t0, y0, g):
            if name == "direct_open":
                return direct_features(c, t, t0, y0, g, lines, cfg)
            return flow_features(c, t-t0, evolve(c, t, cfg), name, lines)

        x, y, plate, w = training_set(train, features)
        paired_predictors, paired_labels, paired_weights = [], [], []
        by_plate = np.array([r["plate"] for r in branches])
        for branch in branches:
            diff = []
            for c, _, t, _ in branch["rows"]:
                args0 = (c.time[c.origin], c.count[c.origin], c.growth)
                maps = [features(replace(c, pulse=pulse), t, *args0) for pulse in (branch["on"][:1], branch["on"])]
                diff.append((maps[1][1] - maps[1][0]) - (maps[0][1] - maps[0][0]))
            paired_predictors.append(np.mean(diff, axis=0))
            paired_labels.append(branch["actual"])
            paired_weights.append(1.)
        xb, yb = np.asarray(paired_predictors), np.asarray(paired_labels)
        wb = balance(by_plate, np.asarray(paired_weights))
        beta = fit_ridge(np.concatenate((x, xb)), np.r_[y, yb], np.r_[balance(plate, w), wb]/2., m["alpha"])
        fit_receipts[name] = dict(shallow_branch_mae_before=float(np.average(abs(xb @ m["coef"]-yb), weights=wb)),
                                  shallow_branch_mae_after=float(np.average(abs(xb @ beta-yb), weights=wb)),
                                  coefficients=beta.tolist())
        m["coef"] = beta
    rows, deep = evaluate(test, declared["menus"], models, lines)
    keep = {"memoryless", "linear", "linear_skip", "mode", "mode_skip", "feedback", "feedback_skip", "direct_open"}
    for row in deep:
        row["scores"] = {k: v for k, v in row["scores"].items() if k in keep}
    for r in rows:
        for arm in ("stop", "redose"):
            r[arm] = {k: v for k, v in r[arm].items() if k in keep}
    shallow = [{k: v for k, v in m.items() if k not in ("rows", "on")} for m in branches]
    outcome = dict(training_menus=shallow, fits=fit_receipts, menus=deep,
                   note="Follow-up after viewing deep results. No deep labels entered fitting.")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "summary.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "predictions.json").write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "prior", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
