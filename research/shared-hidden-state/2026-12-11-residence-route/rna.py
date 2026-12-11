"""Compare shared RNA flows on two real schedules with the same final culture age."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from memory import ACTIVE, TIMES, affine_system, estimate, load_data, weight


CUTS = (4, 10)
MODES = {"both": CUTS, "early_source": (4,), "late_source": (10,)}
TAU = 4.
CURVES = (((0, 10),), ((1, 6), (0, 4)))


def source_material(source, mode):
    result = {}
    for age in MODES[mode]:
        keep = TIMES + age != 14
        result[age] = (TIMES[keep], source["off"][age][keep])
    return result


def read_source_clock(source_curve, time, method):
    known, val = source_curve
    if time <= known[0]:
        return val[0]
    if time >= known[-1]:
        if method == "carry":
            return val[-1]
        i = len(known) - 2
    else:
        i = np.searchsorted(known, time, side="right") - 1
    return val[i] + (time - known[i]) * (val[i + 1] - val[i]) / (known[i + 1] - known[i])


def direct(source, target, permitted, selected, moved, method):
    offset_at = 4 if moved else 2
    offset = target["on"][offset_at][selected] - source["on"][offset_at][selected]

    def at(age, tail):
        observed = age if age in permitted else next(iter(permitted))
        value = read_source_clock(permitted[observed], tail, method)[selected]
        age_offset = source["on"][age][selected] - source["on"][observed][selected]
        return value + age_offset + offset

    ends = np.array([at(age, 14 - age) for age in CUTS])
    updates = np.array([[at(4, t) for t in (2, 4, 6)],
                        [source["on"][4 + t][selected] + offset for t in (2, 4, 6)]])
    return ends, updates


def simulate(state, matrices, path):
    z = state.copy()
    for a, time in path:
        z = expm(time * matrices[a]) @ z
    return z


def measure(ends, updates, truth, true_updates):
    actual = truth[1] - truth[0]
    pred = ends[1] - ends[0]
    real_early = true_updates[1] - true_updates[0]
    early_gap = updates[1] - updates[0] - real_early
    change = pred - actual - early_gap[2]
    return {"D14_schedule_rmse": float(np.sqrt(np.mean((pred - actual)**2))),
            "D14_facts": np.sqrt(np.mean((ends - truth)**2, axis=1)).tolist(),
            "D14_alignment": float(pred @ actual / max(np.linalg.norm(pred) * np.linalg.norm(actual), 1e-12)),
            "near_branch_rmse": np.sqrt(np.mean(early_gap**2, axis=1)).tolist(),
            "common_off_D10_to_D14_contrast_change_rmse": float(np.sqrt(np.mean(change**2)))}


def fold(panel, genes, held, mode, filepath):
    source, target = panel[3 - held], panel[held]
    permitted = source_material(source, mode)
    eligible = np.vstack([*source["on"].values(), source["untreated"],
                          *(entry[1] for entry in permitted.values())])
    selected = np.argsort(-eligible.mean(axis=0), kind="stable")[:2048]
    base = source["untreated"][selected]
    _, _, rotations = np.linalg.svd(eligible[:, selected] - base, full_matrices=False)
    basis = rotations[:4]

    def project(x):
        return (x[..., selected] - base) @ basis.T

    def readout(z):
        return base + z[..., :-2] @ basis

    x_source = {t: project(y) for t, y in source["on"].items()}
    source_withdrawal = [(age, clocks, project(y)) for age, (clocks, y) in permitted.items()]
    on_rate, on_eq = estimate([(np.asarray(ACTIVE), np.stack([x_source[t] for t in ACTIVE]))])
    off_rate, _ = estimate([(np.r_[0, times], np.vstack([x_source[age], z]))
                            for age, times, z in source_withdrawal])
    axis = x_source[10] - x_source[2]
    axis /= np.dot(axis, axis)
    truth = np.stack([target["off"][age][np.flatnonzero(TIMES == (14 - age))[0], selected] for age in CUTS])
    near_truth = np.stack([target["off"][4][:3, selected],
                           np.stack([target["on"][t][selected] for t in (6, 8, 10)])])
    store = {"genes": genes[selected], "base": base, "basis": basis, "truth": truth, "near_truth": near_truth,
             "source_ages": np.array(list(permitted)),
             "source_off_pairs": np.array([(age, time) for age, (clocks, _) in permitted.items() for time in clocks])}
    results = {}

    def record(name, endpoints, near_ends):
        store[name + "_ends"] = endpoints
        store[name + "_near"] = near_ends
        results[name] = measure(endpoints, near_ends, truth, near_truth)

    for method, driver in (("no_memory", np.zeros(5)), ("clock", np.r_[np.zeros(4), 1.]),
                           ("RNA_path", np.r_[axis, 0.])):
        on = affine_system(on_rate, on_eq, TAU, driver)

        def start_at_D2(latent):
            init = (latent @ driver[:-1] + driver[-1]) * (1 - np.exp(-2 / TAU))
            return np.r_[latent, init, 1.]

        early_reference = start_at_D2(x_source[2])
        design, endpoints = [], []
        for age, times, z in source_withdrawal:
            mem = (expm((age - 2) * on) @ early_reference)[-2]
            decay = np.exp(-off_rate * times)[:, None]
            design.append(np.column_stack([1 - decay[:, 0], mem * weight(off_rate, TAU, times)]))
            endpoints.append(z - decay * x_source[age])
        design = np.vstack(design)
        endpoints = np.vstack(endpoints)
        eq, beta = np.linalg.solve(design.T @ design + np.diag([0., .12]), design.T @ endpoints)
        off = affine_system(off_rate, eq, TAU, None, beta)
        matrices = (off, on)
        start = start_at_D2(project(target["on"][2]))
        cut = expm(2 * on) @ start
        updated, skip = cut.copy(), cut.copy()
        updated[:4] = project(target["on"][4])
        skip[:4] = start[:4]
        states = {"open": cut, "updated": updated, "skip_prefix": skip}
        if method != "no_memory":
            reset, swap = cut.copy(), cut.copy()
            reset[-2] = 0.
            swap[-2] = (expm(8 * on) @ start)[-2]
            states.update(reset=reset, swap=swap)
        store[method + "_matrix"] = np.stack(matrices)
        store[method + "_D2"] = start
        for name, prefix in states.items():
            label = method + "_" + name
            final = np.stack([simulate(prefix, matrices, r) for r in CURVES])
            near = np.stack([[simulate(prefix, matrices, [(a, t)]) for t in (2, 4, 6)] for a in (0, 1)])
            store[label + "_D4"] = prefix
            record(label, readout(final), readout(near))

    for kind in ("linear", "carry"):
        for changed in (False, True):
            name = f"direct_{kind}_{'updated' if changed else 'open'}"
            record(name, *direct(source, target, permitted, selected, changed, kind))
    results["zero_difference"] = {"D14_schedule_rmse": float(np.sqrt(np.mean((truth[1] - truth[0])**2))),
                                  "near_branch_rmse": np.sqrt(np.mean((near_truth[1] - near_truth[0])**2,
                                                                      axis=1)).tolist(),
                                  "common_off_D10_to_D14_contrast_change_rmse":
                                      float(np.sqrt(np.mean(((truth[1] - truth[0]) -
                                                            (near_truth[1, 2] - near_truth[0, 2]))**2)))}
    assert not np.any(store["source_off_pairs"].sum(axis=1) == 14)
    np.savez_compressed(filepath, **store)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    genes, panel = load_data(args.source)
    result = {}
    for replicate in (1, 2):
        for mode in MODES:
            label = f"rep{replicate}_{mode}"
            result[label] = fold(panel, genes, replicate, mode, args.out / (label + ".npz"))
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
