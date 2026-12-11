"""Competing-risk state transport, blocking all AU565 trajectories by biological repeat."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

START, CUT = 16, 32
AFTER = (16, 32, 40, 48)
FIT_AFTER = (16, 32, 48)
EDGES = np.array([8, 16, 24, 40, 64])
AGES = 65
MODES = ("pooled", "clock", "destination", "joint", "memoryless")


def phase_age(data, frame):
    transition = data["transition"]
    phase = (transition >= 0) & (transition <= frame)
    age = np.where(phase, frame - transition, frame)
    return phase.astype(int), age


def birth_group(data):
    return (data["birth"] >= 72).astype(int)


def group_weights(data, include_batch=True):
    levels = ["batch", "action"] if include_batch else ["action"]
    w = np.ones(len(data), dtype=float)
    fields = levels + ["workbook", "family"]
    _, groups, count = np.unique(data[fields], return_inverse=True, return_counts=True)
    w /= count[groups]
    for field in (levels, ["batch"] if include_batch else []):
        if field:
            _, index = np.unique(data[field], return_inverse=True)
            w /= np.bincount(index, weights=w)[index]
    return w / w.sum()


def entry_cohort(data):
    return data[(data["movie_end"] >= data["birth"] + CUT + max(AFTER)) & (data["duration"] > START)]


def observed(data, times):
    event = data["event"][:, None]
    duration = data["duration"][:, None]
    return np.where((event > 0) & (duration <= np.asarray(times)), event, 0)


def phase_counts(data, actions):
    # Columns are exposure, exit to the next phase/division, and death.
    risk = np.zeros((len(actions), 2, 2, len(EDGES) + 1, 3))
    for child in data:
        a = actions.index(child["action"])
        birth = int(child["birth"] >= 72)
        event = child["event"]
        total = child["duration"]
        transition = child["transition"]
        assert event != 1 or transition >= 0
        if transition >= 0:
            episodes = ((transition, 1), (total - transition, event))
        else:
            episodes = ((total, event),)
        for phase, (duration, outcome) in enumerate(episodes):
            exposures = np.searchsorted(EDGES, np.arange(duration), side="right")
            risk[a, birth, phase, :, 0] += np.bincount(exposures, minlength=len(EDGES) + 1)
            if outcome:
                risk[a, birth, phase, exposures[-1], outcome] += 1
    return risk


def components(counts):
    global_phase = counts.sum(axis=(0, 1, 3), keepdims=True)
    exposure, exits, deaths = np.moveaxis(global_phase, -1, 0)
    base_q = (exits + deaths + 1) / (exposure + 2)
    base_m = (deaths + 1) / (exits + deaths + 2)
    pooled = counts.sum(axis=0, keepdims=True)
    exposure, exits, deaths = np.moveaxis(pooled, -1, 0)
    pooled_q = (exits + deaths + 40 * base_q) / (exposure + 40)
    pooled_m = (deaths + 8 * base_m) / (exits + deaths + 8)
    exposure, exits, deaths = np.moveaxis(counts, -1, 0)
    return pooled_q, pooled_m, (exits + deaths + 40 * pooled_q) / (exposure + 40), (
        deaths + 8 * pooled_m) / (exits + deaths + 8)


def kernels(counts):
    pooled_q, pooled_m, q, m = components(counts)
    _, _, fixed_q, fixed_m = components(counts.sum(axis=3, keepdims=True))
    shape = q.shape
    choices = ((pooled_q, pooled_m), (q, pooled_m), (pooled_q, m), (q, m), (fixed_q, fixed_m))
    bins = np.searchsorted(EDGES, np.arange(AGES), side="right")
    return {name: np.stack([np.broadcast_to(x, shape)[..., bins] for x in choice], axis=-1)
            for name, choice in zip(MODES, choices)}


def encode(data, time):
    phase, age = phase_age(data, time)
    live = np.zeros((len(data), 2, AGES))
    live[np.arange(len(data)), phase, np.minimum(age, AGES - 1)] = 1
    return live, np.zeros((len(data), 2))


def step(live, settled, law):
    exit_mass = live * law[..., 0]
    death = exit_mass * law[..., 1]
    progression = exit_mass - death
    stay = live - exit_mass
    live = np.pad(stay[:, :, :-1], ((0, 0), (0, 0), (1, 0)))
    live[:, :, -1] += stay[:, :, -1]
    live[:, 1, 0] += progression[:, 0].sum(axis=1)
    settled = settled + np.stack([progression[:, 1].sum(axis=1), death.sum(axis=(1, 2))], axis=1)
    return live, settled


def evolve(state, law, times):
    live, settled = state
    series = []
    for t in range(1, max(times) + 1):
        live, settled = step(live, settled, law)
        if t in times:
            series.append(np.column_stack([live.sum(axis=(1, 2)), settled]))
    return (live, settled), np.stack(series, axis=1)


def conditional(live):
    return live / live.sum(axis=(1, 2), keepdims=True)


def swap_mass(live, data):
    group = np.rec.fromarrays([data["action"], birth_group(data), phase_age(data, START)[0]])
    _, index = np.unique(group, return_inverse=True)
    permuted = live.copy()
    for k in np.unique(index):
        rows = np.flatnonzero(index == k)
        # Reverse workbook block order through a half-group rotation.
        permuted[rows] = live[np.roll(rows, len(rows) // 2)]
    return permuted


def direct_design(data, now, horizons):
    phase, age = phase_age(data, now)
    n = len(horizons)
    t = np.tile(np.asarray(horizons) / 32, len(data))
    birth = np.repeat((data["birth"] - 64) / 64, n)
    phase = np.repeat(phase, n)
    age = np.repeat(age / 32, n)
    return np.column_stack([np.ones(len(t)), phase, age, birth, t, t ** 2,
                            age ** 2, birth ** 2, phase * age, phase * birth,
                            age * birth, t * phase, t * age, t * birth])


def direct(train, test, actions, now):
    pred = np.empty((len(test), len(AFTER), 3))
    fits = {}
    for a in actions:
        source = train[train["action"] == a]
        target = test["action"] == a
        x = direct_design(source, now, FIT_AFTER)
        y = np.eye(3)[observed(source, CUT + np.asarray(FIT_AFTER)).ravel()]
        w = np.repeat(group_weights(source) / len(FIT_AFTER), len(FIT_AFTER))
        penalty = np.full((x.shape[1], 1), 0.01)
        penalty[0] = 1e-6

        def loss(flat):
            coef = flat.reshape(x.shape[1], 3)
            logits = x @ coef
            score = w @ (logsumexp(logits, axis=1) - (y * logits).sum(axis=1))
            grad = x.T @ (w[:, None] * (softmax(logits, axis=1) - y))
            return score + .5 * np.sum(penalty * coef ** 2), (grad + penalty * coef).ravel()

        fitted = minimize(loss, np.zeros(x.shape[1] * 3), jac=True, method="L-BFGS-B",
                          options={"ftol": 1e-10, "gtol": 1e-7, "maxiter": 300})
        assert fitted.success, fitted.message
        coef = fitted.x.reshape(x.shape[1], 3)
        fits[a] = coef
        pred[target] = softmax(direct_design(test[target], now, AFTER) @ coef, axis=1).reshape(-1, len(AFTER), 3)
    return pred, fits


def score(pred, data):
    y = np.eye(3)[observed(data, CUT + np.asarray(AFTER))]
    w = group_weights(data, include_batch=False)
    return {"brier": (w @ ((pred - y) ** 2).sum(axis=2)).tolist(),
            "observed": np.einsum("n,nhc->hc", w, y).tolist(),
            "predicted": np.einsum("n,nhc->hc", w, pred).tolist(),
            "by_action": {
                a: (group_weights(data[data["action"] == a], False) @
                    ((pred[data["action"] == a] - y[data["action"] == a]) ** 2).sum(axis=2)).tolist()
                for a in sorted(set(data["action"]))}}


def matched_exit(data):
    # Everyone is eligible for the same 40 h by birth time. G1 starts at birth,
    # and S/G2 uses entry by hour 16 to keep 24 h of common support.
    d = data[data["movie_end"] >= data["birth"] + CUT + max(AFTER)]
    out = {}
    for phase in ("G1", "S/G2"):
        probs = {}
        for a in sorted(set(d["action"])):
            source = d[d["action"] == a]
            if phase == "G1":
                # Survival to hour 8 applies only to the forecasting cohort.
                moved = source["transition"] >= 0
                episodes = np.where(moved, source["transition"], source["duration"])
                death = ~moved & (source["event"] == 2)
                exits = moved | death
                limit = CUT + max(AFTER)
            else:
                source = source[(source["transition"] >= 0) & (source["transition"] <= CUT)]
                episodes = source["duration"] - source["transition"]
                death = source["event"] == 2
                exits = source["event"] > 0
                limit = max(AFTER)
            w = group_weights(source, False)
            h = np.arange(limit + 1)
            moved = episodes[:, None] <= h
            complete = w @ (moved & exits[:, None])
            died = w @ (moved & death[:, None])
            points = {}
            for u in (.25, .5, .75):
                j = np.searchsorted(complete, u)
                if j == len(h):
                    continue
                previous = complete[j - 1] if j else 0
                prev_death = died[j - 1] if j else 0
                death_mass = died[j] - prev_death
                other_mass = complete[j] - previous - death_mass
                points[str(u)] = [float(h[j] / 2), float(prev_death + max(0., u - previous - other_mass)),
                                  float(prev_death + min(death_mass, u - previous))]
            probs[a] = {"cells": len(source), "death_at_fixed_12h": float(died[24]),
                        "exit_at_fixed_12h": float(complete[24]), "matched_exit": points}
        out[phase] = probs
    return out


def fit(train, train_all, test, actions, output):
    counts = phase_counts(train_all, actions)
    fitted = kernels(counts)
    action = np.searchsorted(actions, test["action"])
    birth = birth_group(test)
    initial = encode(test, START)
    survivors = test["duration"] > CUT
    cut = test[survivors]
    labels = {"open": {}, "survivor": {}}
    storage = {"test": test, "survivor_mask": survivors, "counts": counts}

    def register(mode, name, pred):
        assert np.min(pred) >= -1e-12 and np.max(np.abs(pred.sum(axis=2) - 1)) < 1e-12
        storage[mode + "_" + name] = pred
        labels[mode][name] = score(pred, test if mode == "open" else cut)

    for mode, k in fitted.items():
        law = k[action, birth]
        cached, before = evolve(initial, law, [CUT - START])
        live, settled = cached
        for name, v in (("live", live), ("settled", settled), ("kernel", k), ("cut_probability", before)):
            storage[f"{mode}_{name}"] = v
        register("open", mode, evolve(cached, law, AFTER)[1])
        alive = conditional(live)
        zero = np.zeros((len(cut), 2))
        register("survivor", mode, evolve((alive[survivors], zero), law[survivors], AFTER)[1])
        if mode != "joint":
            continue
        phase, age = phase_age(test, START)
        stayed = np.zeros_like(alive)
        stayed[np.arange(len(test)), phase, np.minimum(age + CUT - START, AGES - 1)] = 1
        reset_age = np.zeros_like(alive)
        reset_age[..., 0] = alive.sum(axis=2)
        for name, state in (("skip", stayed), ("reset_age", reset_age), ("swap", swap_mass(alive, test))):
            register("open", name, evolve((state * live.sum(axis=(1, 2), keepdims=True), settled),
                                          law, AFTER)[1])
            register("survivor", name, evolve((state[survivors], zero), law[survivors], AFTER)[1])
        register("survivor", "observed", evolve(encode(cut, CUT), law[survivors], AFTER)[1])
        obs_phase = phase_age(cut, CUT)[0]
        phase_only = alive[survivors].copy()
        phase_only[np.arange(len(cut)), 1 - obs_phase, :] = 0
        register("survivor", "observed_phase_only", evolve((conditional(phase_only), zero), law[survivors], AFTER)[1])
    for mode, name, source, target, now in (
        ("open", "direct", train, test, START),
        ("survivor", "direct", train[train["duration"] > CUT], cut, START),
        ("survivor", "observed_direct", train[train["duration"] > CUT], cut, CUT),
    ):
        pred, coefs = direct(source, target, actions, now)
        register(mode, name, pred)
        storage[f"{mode}_{name}_coefs"] = np.stack([coefs[a] for a in actions])
    np.savez_compressed(output, **storage)
    return labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.panel, allow_pickle=False) as f:
        data = f["cells"]
    eligible = entry_cohort(data)
    actions = sorted(set(data["action"]))
    result = {"panel_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
              "actions": actions, "horizons_after_cut": [h / 2 for h in AFTER], "folds": {}}
    for batch in sorted(set(data["batch"])):
        test = eligible[eligible["batch"] == batch]
        train = eligible[eligible["batch"] != batch]
        train_all = data[data["batch"] != batch]
        out = fit(train, train_all, test, actions, args.output / f"{batch}.npz")
        out["support"] = {
            a: {"open": int((test["action"] == a).sum()),
                "survivor": int(((test["action"] == a) & (test["duration"] > CUT)).sum()),
                "events_by_horizon": {str(e): (observed(test[test["action"] == a],
                                                        CUT + np.asarray(AFTER)) == e).sum(axis=0).tolist()
                                      for e in (0, 1, 2)}}
            for a in actions}
        out["matched_exit"] = matched_exit(data[data["batch"] == batch])
        result["folds"][batch] = out
    (args.output / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
