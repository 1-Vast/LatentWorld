"""Independent hourly propagation and score replay for the registered schedules."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply


ASSIGN = [(c, f, p) for c in (0, 1) for f, p in ((0, 0), (1, 0), (0, 1))]
PROJECTION = np.eye(4)[[3, 3, 3, 0, 1, 2, 3]]
TIME = (12, 24)


def delta(a, b):
    return float(np.max(abs(np.asarray(a) - np.asarray(b))))


def hours_generator(q, start, end, ch_end, pd_start=999, tempo=1.):
    by_hour = []
    for hour in range(start, end):
        a = (int(hour < ch_end), int(hour < 24), int(hour >= pd_start))
        factor = 1. if hour < 24 else tempo
        by_hour.append(factor * q[ASSIGN.index(a)].T / 24)
    return by_hour


def simulate(state, generators):
    for g in generators:
        state = expm_multiply(g, state)
    return state


def check_metrics(z, truth, values, names):
    residual = (z[0] - z[1]) - (truth[0] - truth[1])
    values_out = [delta(np.linalg.norm(residual, axis=1) / np.sqrt(z.shape[-1]), values["branch_rmse"])]
    for choice in ("PN", "M"):
        j = names.index(choice)
        best = np.argmax(z[:, :, j], axis=0)
        gap = truth[:, :, j].max(0) - truth[best, np.arange(len(best)), j]
        values_out.append(delta(gap, values["observed_proportion_regret"][choice]))
    return values_out


def branch(a, result):
    check = []
    q = a["Q"]
    cut = int(a["cut_time"])
    t = int(a["threshold"])
    qexp = np.array([simulate(a["p0"], hours_generator(q, 0, cut, 72, tempo=tempo))
                     for tempo in (1., float(a["tempo"]))])
    check.append(delta(qexp, np.array([a["cut_base_open"], a["cut_clock_open"]])))
    check.append(delta(qexp[0], a["cut_delay_open"]))
    for key, values in result["metrics"].items():
        prediction = a["pred_" + key]
        check.extend(check_metrics(prediction, a["truth"], values, ("EPI", "Tr", "AN", "PN", "M", "CE", "UT")))
    for mode in ("base", "clock", "delay"):
        cutnames = [name for name in a.files if name.startswith("cut_" + mode + "_")]
        for key in cutnames:
            u = a[key]
            temp = float(a["tempo"]) if mode == "clock" else 1.
            shorter = cut + max(cut - t, 0) if mode == "delay" and t != -1 else cut
            series = np.array([[simulate(u, hours_generator(q, cut, cut + h, w, tempo=temp)) for h in TIME]
                               for w in (shorter, 72)])
            check.append(delta(series, a["pred_" + key[4:]]))
    return check


def pd(a, result):
    check = []
    cut = int(a["cut_time"])
    q = a["Q"]
    p3 = a["p3"]
    pt = simulate(p3, hours_generator(q, 24, cut, 72))
    check.append(delta(pt, a["guess"]))
    for mode, state in (("open", pt), ("skip", p3)):
        predictions = np.stack([simulate(state, hours_generator(q, cut, cut+24, cut, x)) @ PROJECTION
                                for x in (cut, 999)])[:, None]
        check.append(delta(predictions, a["pred_" + mode]))
    for key, v in result["metrics"].items():
        check.extend(check_metrics(a["pred_" + key], a["truth"], v, ("PN", "M", "CE", "UT")))
    return check


def pulse(a, result):
    check = []
    q = a["Q"]
    compressed = q[4].T / 24  # CHIR and exogenous FGF both present.
    no = q[1].T / 24  # CHIR absent, FGF present.
    p = simulate(a["start"], ([no] * 3 + [compressed] * 3) * 2)
    c = simulate(a["start"], [compressed] * 12)
    check.extend([delta(p, a["pulse_cut"]), delta(c, a["continuous_cut"])])
    on = q[3].T / 24
    off = q[0].T / 24
    for key, prefix in (("open", p), ("skip", a["start"]), ("measured", a["measured_cut"])):
        predicted = np.stack([[simulate(prefix, [off] * 3 + [on] * (h-3)) for h in TIME],
                              [simulate(prefix, [on] * h) for h in TIME]])
        check.append(delta(predicted, a["pulse_" + key]))
    for tag, truth, val in (("history", a["truth_history"], result["same_age_history"]),
                            ("pulse", a["truth_pulse"], result["held_order"])):
        for key, z in val.items():
            check.extend(check_metrics(a[tag + "_" + key], truth, z, ("EPI", "Tr", "AN", "PN", "M", "CE", "UT")))
    return check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    data = json.loads((args.run / "scores.json").read_text())
    report = {}
    for label, methods in (("branch", branch), ("second_action", pd)):
        for key, result in data[label].items():
            with np.load(args.run / (key + ".npz"), allow_pickle=False) as f:
                assert delta(f["Q"].sum(axis=2), 0) < 2e-12
                errors = methods(f, result)
                assert max(errors) < 3e-12
                metrics = {"checks": len(errors), "max_absolute_error": max(errors)}
                if label == "branch":
                    projection = np.eye(6)[[0, 1, 2, 2, 3, 4, 5]]
                    y = f["truth"] @ projection
                    metrics["merged_neural_rmse"] = {}
                    for model in result["metrics"]:
                        z = f["pred_" + model] @ projection
                        residual = (z[0] - z[1]) - (y[0] - y[1])
                        metrics["merged_neural_rmse"][model] = (np.linalg.norm(residual, axis=1) /
                                                                  np.sqrt(len(projection.T))).tolist()
                report[key] = metrics
    with np.load(args.run / "pulse.npz", allow_pickle=False) as f:
        checks = pulse(f, data["pulse"])
    assert max(checks) < 3e-12
    report["pulse"] = {"checks": len(checks), "max_absolute_error": max(checks)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
