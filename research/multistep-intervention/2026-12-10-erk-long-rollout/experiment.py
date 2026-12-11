"""Frozen ten-minute ERK transition and horizon-specific baselines on recorded schedules."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ORIGINAL = "1011010011110000101"
PENALTIES = (1, 16, 128, 1024)


def get_rows(panel, repeats, view, horizon, cut):
    pattern = ORIGINAL if view == 1 else "".join(str(1 - int(bit)) for bit in ORIGINAL)
    bits = np.array(list(pattern), dtype=int)
    padded = np.zeros(181, dtype=int)
    padded[::10] = bits
    offsets = np.array([-1, -5, -11])
    rows = {key: [] for key in ("info", "actions", "start", "observed_mid", "truth")}
    for repeat in repeats:
        time, trace, light = [panel[f"r{repeat}_{key}"] for key in ("time", "y", "light")]
        assert np.all(np.diff(time) == 1)
        origin, = [t for t in range(11, len(time) - 199)
                   if np.array_equal(light[t:t + 181], padded)]
        for slot in range(len(bits) - horizon + 1):
            t = origin + 10 * slot
            start = trace[:, t + offsets]
            mid = trace[:, t + 10 * cut + offsets]
            end = trace[:, t + 10 * horizon + offsets[:2]]
            tracks = np.flatnonzero(np.isfinite(np.column_stack((start, mid, end))).all(axis=1))
            assert len(tracks) >= 2
            rows["info"].append(np.column_stack((
                np.full(len(tracks), repeat), np.full(len(tracks), view),
                np.full(len(tracks), slot), tracks)))
            rows["actions"].append(np.tile(bits[slot:slot + horizon], (len(tracks), 1)))
            rows["start"].append(start[tracks].astype(np.float64))
            rows["observed_mid"].append(mid[tracks].astype(np.float64))
            rows["truth"].append(end[tracks].astype(np.float64))
    return {k: np.vstack(v) for k, v in rows.items()}


def rollout(step, start, actions):
    state = start
    for action in actions.T:
        state = step(state, action)
    return state


def direct_features(state, actions, slot, clock):
    level, near, far = state.T
    fast = level - near
    slow = level - far
    shape = np.column_stack((level, fast, slow, fast*fast, slow*slow, fast*slow))
    # Each action column is a physical lag to the endpoint. Its weight is shared
    # across all occurrences, including unseen strings in the complementary field.
    blocks = [shape, actions, actions[:, :-1] * actions[:, 1:],
              (shape[:, :, None] * actions[:, None, :]).reshape(len(state), -1)]
    if clock:
        blocks.extend([slot[:, None] / 18, np.eye(19)[slot]])
    return np.column_stack(blocks)


def ridge(features, targets, penalty):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1
    bias = targets.mean(axis=0)
    x = (features - mean) / scale
    weight = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (targets - bias))
    return dict(mean=mean, scale=scale, bias=bias, weight=weight, penalty=np.array(penalty))


def readout(fit, features):
    return ((features - fit["mean"]) / fit["scale"]) @ fit["weight"] + fit["bias"]


def select_direct(train, test, cut, observed, clock):
    pos = cut if observed else 0
    state_key = "observed_mid" if observed else "start"
    x_train = train[state_key]
    x_test = test[state_key]
    features = direct_features(x_train, train["actions"][:, pos:], train["info"][:, 2] + pos, clock)
    query = direct_features(x_test, test["actions"][:, pos:], test["info"][:, 2] + pos, clock)
    check = train["info"][:, 0] == 3
    targets = train["truth"] - x_train[:, :1]
    validation = {}
    for penalty in PENALTIES:
        fit = ridge(features[~check], targets[~check], penalty)
        p = x_train[check, :1] + readout(fit, features[check])
        validation[penalty] = by_slot(train["info"][check], p, train["truth"][check])["rmse"]
    penalty = min(validation, key=validation.get)
    fit = ridge(features, targets, penalty)
    return x_test[:, :1] + readout(fit, query), fit, validation


def participant_groups(info):
    for repeat, view, slot in np.unique(info[:, :3], axis=0):
        yield np.flatnonzero((info[:, :3] == [repeat, view, slot]).all(axis=1))


def replacements(step, train, test, mid, cut):
    permutations = np.arange(len(mid))
    for ids in participant_groups(test["info"]):
        assert np.all(np.diff(test["info"][ids, 3]) > 0)
        permutations[ids] = np.roll(ids, 1)
    swapped = mid[permutations] - test["start"][permutations, :1] + test["start"][:, :1]
    train_mid = rollout(step, train["start"], train["actions"][:, :cut])
    delta = train_mid - train["start"][:, :1]
    samples = {}
    for ids in participant_groups(train["info"]):
        key = tuple(train["actions"][ids[0], :cut])
        samples.setdefault(key, []).append(delta[ids].mean(axis=0))
    all_delta = np.vstack([np.vstack(v) for v in samples.values()]).mean(axis=0)
    means = {key: np.mean(values, axis=0) for key, values in samples.items()}
    common = np.vstack([means.get(tuple(prefix), all_delta) for prefix in test["actions"][:, :cut]])
    return swapped, test["start"][:, :1] + common


def by_slot(info, predictions, truth):
    squared = (predictions - truth) ** 2
    slot_mse = np.vstack([squared[ids].mean(axis=0) for ids in participant_groups(info)])
    return {"rmse": float(np.sqrt(slot_mse).mean()), "mse": float(slot_mse.mean()),
            "rows": len(info), "slots": len(slot_mse),
            "finite_rows": int(np.isfinite(predictions).all(axis=1).sum())}


def scores(info, predictions, truth):
    by_group, by_view = {}, {}
    for view in (1, 2):
        groups = []
        for repeat in (4, 5):
            keep = (info[:, 0] == repeat) & (info[:, 1] == view)
            group = by_slot(info[keep], predictions[keep], truth[keep])
            by_group[f"r{repeat}_v{view}"] = group
            groups.append(group)
        by_view[str(view)] = {key: float(np.mean([g[key] for g in groups]))
                              for key in ("rmse", "mse")}
    return {"by_group": by_group, "by_view": by_view}


def support(train, test, cut):
    def strings(rows, sl):
        return ["".join(map(str, a)) for a in np.unique(rows["actions"][:, sl], axis=0)]
    result = {}
    for label, sl in (("full", slice(None)), ("prefix", slice(cut)), ("suffix", slice(cut, None))):
        seen = set(strings(train, sl))
        views = {}
        for view in (1, 2):
            slots = test["actions"][(test["info"][:, 0] == 4) & (test["info"][:, 1] == view)]
            slot_ids = test["info"][(test["info"][:, 0] == 4) & (test["info"][:, 1] == view), 2]
            bits = ["".join(map(str, slots[slot_ids == s][0, sl])) for s in np.unique(slot_ids)]
            views[str(view)] = {"matched_slots": sum(b in seen for b in bits), "slots": len(bits),
                                "test_unique": sorted(set(bits))}
        result[label] = {"train_unique": sorted(seen), "by_view": views}
    return result


def contents(function):
    return dict(zip(function.__code__.co_freevars, (v.cell_contents for v in function.__closure__)))


def finite_json(obj):
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main(legacy, out):
    files = ["run.py", "development.json", "panel.npz", "complement-panel.npz"]
    hashes = {name: hashlib.sha256((legacy / name).read_bytes()).hexdigest() for name in files}
    spec = importlib.util.spec_from_file_location("legacy_erk", legacy / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    development = json.loads((legacy / "development.json").read_text(encoding="utf-8"))
    assert development["kept"] == [1, 2, 5, 6, 7, 8]
    assert hashes["panel.npz"] == development["panel_sha256"]
    predictions, weights = {}, {}
    summary = {"legacy_sha256": hashes, "horizons": {}, "train_repeats": [1, 2, 3],
               "test_repeats": [4, 5], "frozen_flags": development["kept"]}
    with np.load(legacy / "panel.npz", allow_pickle=False) as orig, \
         np.load(legacy / "complement-panel.npz", allow_pickle=False) as comp:
        folds = {r: module.make_fold(orig, r) for r in (1, 2, 3)}
        step, phase = module.train(folds, (1, 2, 3), set(development["kept"]))
        for label, fn in (("old_step", step), ("old_phase", phase)):
            params = contents(contents(fn)["fit"])
            for key in ("mean", "scale", "bias", "weight"):
                weights[f"{label}_{key}"] = params[key]
        for h, cut in ((4, 2), (8, 4), (12, 4)):
            train = get_rows(orig, (1, 2, 3), 1, h, cut)
            views = [get_rows(panel, (4, 5), v, h, cut) for v, panel in ((1, orig), (2, comp))]
            test = {key: np.vstack([view[key] for view in views]) for key in views[0]}
            x = test["start"]
            mid = rollout(step, x, test["actions"][:, :cut])
            swapped, common = replacements(step, train, test, mid, cut)
            sources = {"open": mid, "swap": swapped, "common": common,
                       "restart": test["observed_mid"], "skip": x}
            methods = {key: rollout(step, state, test["actions"][:, cut:])[:, :2]
                       for key, state in sources.items()}
            methods["carry"] = np.repeat(x[:, :1], 2, axis=1)
            validation = {}
            for key, observed, clock in (("direct", False, True), ("direct_no_clock", False, False),
                                         ("restart_direct", True, True)):
                methods[key], coef, validation[key] = select_direct(train, test, cut, observed, clock)
                for name, value in coef.items():
                    weights[f"h{h}_{key}_{name}"] = value
            arrays = dict(test, predicted_mid=mid, swapped_mid=swapped, common_mid=common, **methods)
            predictions.update({f"h{h}_{k}": v for k, v in arrays.items()})
            summary["horizons"][str(h)] = {
                "cut": cut, "train_rows": len(train["info"]), "n_test": len(test["info"]),
                "support": support(train, test, cut), "validation_rmse": validation,
                "scores": {k: scores(test["info"], p, test["truth"]) for k, p in methods.items()}}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", **predictions)
    np.savez_compressed(out / "weights.npz", **weights)
    (out / "summary.json").write_text(
        json.dumps(finite_json(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.legacy, args.out)
