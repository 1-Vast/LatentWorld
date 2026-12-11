"""Verify stored physical-clock forecasts against raw counts and saved model states."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from serial_flow import load
from shape import H


CHECK = ("paired_linear", "paired_feedback", "anchor_exposure_capped", "anchor_time_capped",
         "paired_linear_updated", "direct_updated", "zero_branch")


def replay(z0, span, start, treatment, fitted, co):
    """Use scalar closed forms separate from the archived feature and traversal implementations."""
    stop, switch, gain, features = span, list(start), co.dose, []
    a, b, c, r = z0
    previous = co.time[treatment]
    for h in stop:
        boundaries = sorted({x for pair in switch for x in pair if previous < x < h} | {h})
        for end in boundaries:
            u = gain if any(x <= (previous+end)/2 < y for x, y in switch) else 0.
            t = end-previous
            theta = fitted[0 if u > 0 else 1]
            decay = np.exp(-t/theta)
            dr_integral = u*t+(r-u)*theta*(1.-decay)
            a += u*t
            b += dr_integral
            c += u*dr_integral
            r = u+(r-u)*decay
            previous = end
        elapsed = h-co.time[treatment]
        f = [elapsed, elapsed*co.growth, elapsed*co.count[co.origin], a-z0[0], b-z0[1], c-z0[2]]
        features.append(np.asarray(f)/24.)
    return np.array(features)


def verify(source, run):
    src = json.loads((source/"runs/frozen/summary.json").read_text(encoding="utf-8"))
    other = json.loads((source/"runs/branch/summary.json").read_text(encoding="utf-8"))
    read = json.loads((run/"scores.json").read_text(encoding="utf-8"))
    stored = json.loads((run/"predictions.json").read_text(encoding="utf-8"))
    cultures = load(source/"panels/howard_trajectories.npz")
    lookup = {(c.plate,c.well): c for c in cultures}
    lines = src["lines"]
    maximum_prediction_error = count = series = calls = 0
    age = {"inside": [], "after": []}
    for menu in read["menus"]:
        plate, decision = menu["plate"], menu["cut_h"]
        choose = [r for r in stored if (r["plate"], r["decision"]) == (plate, decision)]
        assert len(choose) == 24
        histories = [menu["stop_pulses"], menu["redose_pulses"]]
        continued = next(lookup[plate,r["well"]] for r in choose if r["actual_arm"] == 1)
        true, arm = [], []
        for row in choose:
            culture = lookup[plate, row["well"]]
            assert len(culture.pulse) == histories[row["actual_arm"]]
            t = culture.time
            images = np.asarray(row["endpoint"])
            k = t.searchsorted(row["cut_image"])
            end = t.searchsorted(images)
            np.testing.assert_array_equal(np.r_[t[k], t[end]], np.r_[row["cut_image"], images])
            y = culture.count[end]-culture.count[k]
            np.testing.assert_allclose(y, row["truth"], atol=1e-12)
            true.append(y); arm.append(row["actual_arm"])
            count += len(y)
            for name, state in row["state"].items():
                tag, variant = name.split("_")[:2]
                rates = src["models"][variant]["config"]
                weights = (other["fits"][variant]["coefficients"] if tag == "paired"
                           else src["models"][variant]["coef"])
                dimension = 6 if variant == "feedback" else 5 if variant != "memoryless" else 4
                cf = np.asarray(weights).reshape(-1, dimension)[[0, lines.index(culture.line)+1]].sum(0)
                for a, n in enumerate(histories):
                    f = replay(state, images, continued.pulse[:n], k, rates, culture)
                    residual = f[:, :dimension]@cf-np.asarray(row["prediction"][name])[a]
                    maximum_prediction_error = max(maximum_prediction_error, float(abs(residual).max()))
                    calls += len(images)
        true, arm = np.asarray(true), np.asarray(arm)
        matched = true[arm == 1].mean(0)-true[arm == 0].mean(0)
        np.testing.assert_allclose(matched, menu["truth_branch"], atol=1e-12)
        for method, scores in menu["scores"].items():
            x = np.asarray([r["prediction"][method] for r in choose])
            d = (x[:, 1]-x[:, 0]).mean(0)
            np.testing.assert_allclose(d, scores["branch"], atol=1e-12)
            np.testing.assert_allclose(abs(d-matched), scores["abs_branch_error"], atol=1e-12)
            shape = (d-matched)-(d-matched)[3]
            np.testing.assert_allclose(abs(shape), scores["anchored_shape_error"], atol=1e-12)
            error = x[np.arange(len(x)),arm]-true
            np.testing.assert_allclose(np.sqrt(np.mean([np.mean(error[arm==i]**2,axis=0) for i in (0,1)],axis=0)),
                                       scores["factual_rmse"], atol=1e-12)
            series += len(d)*4
        for i, clock in enumerate(menu["endpoint_age"]):
            if H[i] != 48:
                values = {m: {k: menu["scores"][m][k][i] for k in ("anchored_shape_error", "abs_branch_error")}
                          for m in CHECK}
                age["inside" if clock <= 360 else "after"].append((plate, values))
    assert maximum_prediction_error < 1e-10
    age_metrics = {}
    for domain, rows in age.items():
        plates = sorted({p for p, _ in rows})
        by_plate = {p: [v for pp, v in rows if pp == p] for p in plates}
        age_metrics[domain] = dict(points=len(rows),
                                   by_plate={p: {m: {k: float(np.mean([r[m][k] for r in v]))
                                                      for k in v[0][m]} for m in CHECK} for p,v in by_plate.items()})
    archive = {a: sha256((source/a).read_bytes()).hexdigest()
               for a in ("panels/howard_trajectories.npz", "panels/manifest.json",
                         "runs/frozen/summary.json", "runs/branch/summary.json")}
    return dict(replayed_outcomes=count, scores_checked=series, clock_flows_replayed=calls,
                max_clock_replay_error=maximum_prediction_error, age_support=age_metrics, frozen_sources=archive)


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(a) for a in sys.argv[1:])), indent=2))
