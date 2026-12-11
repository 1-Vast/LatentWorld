"""Transfer a short combination-arm readout to two unprobed single agents."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from audit import load_raw
from composition import CALIBRATION, schedules
from mda import generator, ridge


AGES = (4., 7., 11., 14.)


def measurement(source):
    observations = []
    protocol = schedules()
    for study, (slopes, offsets) in CALIBRATION.items():
        file = source / "authors/Validation/_Excel" / f"{study}_master_fluorescence_results.xlsx"
        raw = load_raw(file)[:, 1:4]
        signals = raw[:, :, :, 1:, :]
        numbers = (10. ** np.array(offsets)[None, None, None, :, None] *
                   signals ** np.array(slopes)[None, None, None, :, None])
        for dose in range(3):
            arm = np.array([5 + dose, 14 + dose, 17 + dose])
            assert np.all(protocol[arm, :2] == 5+dose)
            assert np.array_equal(protocol[arm, 2:], [[5+dose]*2, [1]*2, [2+dose]*2])
            for mix in range(3):
                subset = numbers[arm, mix]
                typed = np.isfinite(subset) & (subset > 0)
                for dish in range(3):
                    scoring = np.arange(3) != dish
                    if not typed[0, dish, :, [0, 2, 3, 4, 5]].all():
                        continue
                    if not typed[1:, scoring, :, 4:].all():
                        continue
                    own = subset[0, dish]
                    y = subset[1:, scoring].mean(axis=1)
                    assert y.shape == (2, 2, 9)
                    reference = own[:, 4] / own[:, 4].sum()
                    count_growth = np.log(y[:, :, 5:] / y[:, :, 4, None]).transpose(2, 0, 1)
                    factual = np.log(y[:, :, 5:].sum(axis=1) / y[:, :, 4, None].sum(axis=1)).T
                    images = raw[arm[1:], mix][:, scoring, 0, 4:].mean(axis=1)
                    if not np.isfinite(images).all() or np.any(images <= 0):
                        continue
                    area = np.log(images[:, -1] / images[:, 0])
                    def state(t):
                        n = own[:, t]
                        return np.array([np.log(n.sum()), np.log(n[1] / n[0])])
                    earlier, current = state(0), state(4)
                    f = np.r_[earlier, current, current-earlier, dose / 2,
                              int("Pacli" in study), int(study.startswith("MCF7"))]
                    observations.append({
                        "system": study, "dose": dose, "mix": mix, "dish": dish, "features": f,
                        "probe": np.log(own[:, 5] / own[:, 4]), "sham": np.log(own[:, 3] / own[:, 2]),
                        "target": count_growth, "observed": factual, "area": area, "fraction": reference,
                    })
    return observations


def grouped_oof(x, y, key):
    out = np.empty_like(y)
    for j in np.unique(key):
        hold = key == j
        out[hold] = ridge(x[~hold], y[~hold], x[hold], 2.)
    return out


def integral(G, t):
    k = G.shape[0]
    matrix = np.zeros((2*k, 2*k))
    matrix[:k, :k] = G
    matrix[:k, k:] = np.eye(k)
    return expm(matrix * t / 14)[:k, k:]


def dynamics(residuals, goal):
    def corrections(z, pars):
        G = generator(pars, 2, False)
        inv = np.linalg.solve(integral(G, 4), np.eye(2))
        return np.stack([z @ inv @ integral(G, t) for t in AGES], axis=1)

    def objective(p):
        delta = corrections(residuals, p)[:, :, None, :] - goal
        return np.r_[delta.ravel() / np.sqrt(len(goal) * len(AGES) * 2), .1 * p]

    fit = least_squares(objective, np.full(4, .14), bounds=(-3., 3.), max_nfev=300, ftol=1e-9)
    assert fit.success, fit.message
    return fit.x, corrections


def get(rows, name):
    return np.stack([row[name] for row in rows])


def evaluate(train, hold):
    x, xx = get(train, "features"), get(hold, "features")
    y = get(train, "target")
    actual = get(hold, "observed")
    fraction = get(hold, "fraction")
    groups = np.array([f"{r['system']}_{r['dose']}_{r['mix']}" for r in train])
    packed = y.reshape(len(train), -1)
    y_ref_train = grouped_oof(x, packed, groups).reshape(y.shape)
    y_ref = ridge(x, packed, xx, 2.).reshape(len(hold), 4, 2, 2)
    results = {"open": y_ref, "population": np.broadcast_to(y.mean(axis=0)[None], y_ref.shape)}
    for mode in ("probe", "sham"):
        early = get(train, mode)
        test = get(hold, mode)
        innovation = early - grouped_oof(x, early, groups)
        residual = test - ridge(x, early, xx, 2.)
        model, apply = dynamics(innovation, y - y_ref_train)
        results[f"shared_{mode}"] = y_ref + apply(residual, model)[:, :, None, :]
        results[f"direct_{mode}"] = ridge(np.c_[x, early], packed, np.c_[xx, test], 2.).reshape(y_ref.shape)
        if mode == "probe":
            results["constant_probe"] = y_ref + residual[:, None, None, :] * (np.asarray(AGES)[None, :, None, None]/4)
            swap = np.empty_like(residual)
            for system, dose, dish in sorted({(r["system"], r["dose"], r["dish"]) for r in hold}):
                group = [i for i, r in enumerate(hold) if (r["system"], r["dose"], r["dish"]) == (system, dose, dish)]
                swap[group] = residual[np.roll(group, 1)]
            results["shared_wrong"] = y_ref + apply(swap, model)[:, :, None, :]
    prediction = {}
    counts = {}
    other = get(hold, "area")
    for name, typed in results.items():
        total = np.log(np.sum(np.exp(typed) * fraction[:, None, None,:], axis=-1))
        predicted = total[:, -1]
        best = np.isclose(predicted, predicted.min(axis=1, keepdims=True), atol=1e-12, rtol=0.).astype(float)
        best /= best.sum(axis=1, keepdims=True)
        error = (total - actual)
        rel = error[:, :, 0] - error[:, :, 1]
        counts[name] = np.column_stack([rel[:, -1] ** 2,
                                       (best * actual[:, -1]).sum(axis=1) - actual[:, -1].min(axis=1),
                                       (best * other).sum(axis=1) - other.min(axis=1),
                                       np.mean(rel ** 2, axis=1)])
        prediction[name] = total
    return counts, prediction, actual


def run(observations, out):
    outputs = {}
    for split in ("dose", "system"):
        keys = sorted(set((r["system"], r["dose"] if split == "dose" else None) for r in observations))
        compiled = []
        for system, dose in keys:
            hold = [r for r in observations if r["system"] == system and (dose is None or r["dose"] == dose)]
            if dose is None:
                train = [r for r in observations if r["system"] != system]
            else:
                train = [r for r in observations if r["system"] == system and r["dose"] != dose]
            s, prediction, actual = evaluate(train, hold)
            labels = np.array([(r["system"], r["dose"], r["mix"], r["dish"]) for r in hold])
            compiled += [(tuple(label[:3]), {k: y[i] for k, y in s.items()}) for i, label in enumerate(labels)]
            np.savez_compressed(out / f"{split}_{system}_{dose}.npz", labels=labels, actual=actual, **prediction)
        per_group = [by for _, by in compiled]
        named = sorted(set(label for label, _ in compiled))
        averaging = np.array([label for label, _ in compiled])
        outputs[split] = {}
        for model in per_group[0]:
            a = np.stack([row[model] for row in per_group])
            equal = np.stack([a[(averaging == key).all(axis=1)].mean(axis=0) for key in named])
            scores = equal.mean(axis=0)
            by_system = {system: equal[[s[0] == system for s in named]].mean(axis=0).tolist()
                         for system in sorted({s[0] for s in named})}
            outputs[split][model] = {"D28_branch_rmse": float(np.sqrt(scores[0])),
                                     "D28_count_regret": float(scores[1]), "D28_area_regret": float(scores[2]),
                                     "all_ages_branch_rmse": float(np.sqrt(scores[3])), "menus": len(named),
                                     "rotations": len(averaging), "by_system": by_system}
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    scores = run(measurement(args.source), args.out)
    (args.out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
