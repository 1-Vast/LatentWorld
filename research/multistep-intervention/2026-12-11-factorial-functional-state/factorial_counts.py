"""Test whether stored group composition explains real functional history-by-action contrasts."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp

from composition import CALIBRATION, TIMES, schedules
from functional_feedback import composition, direct_increments, fit
from functional_residual import train as age_residual


MODES = ("constant", "age", "direct", "snapshot", "feedback", "age_snapshot", "age_feedback")


def cases(excluded):
    plans = schedules()
    routes = {tuple(row): j for j, row in enumerate(plans) if j not in excluded}
    assert len(routes) == len(plans) - len(excluded)
    for d in (2, 3, 4):
        contexts = {}
        for h in (1, d, d+3):
            keys = [(h, h, a, a) for a in (1, d)]
            if set(keys).issubset(routes):
                contexts[h] = [routes[k] for k in keys]
        for mix in range(3):
            for h, k in combinations(contexts, 2):
                yield "history", d, [h, k], [mix, mix], [contexts[h], contexts[k]]
        for h in contexts:
            for i, j in combinations(range(3), 2):
                yield "seed", d, [h, h], [i, j], [contexts[h], contexts[h]]


def read_inputs(counts, area, routes, mixes):
    raw_counts, raw_area = [], []
    for r, m in zip(routes, mixes):
        raw_counts.append(counts[:, r, m])
        raw_area.append(area[:, r, m])
    typed, imaged = np.asarray(raw_counts), np.asarray(raw_area)
    if not np.isfinite(typed[:, [0, 4, -1]]).all() or not np.isfinite(imaged[:, [0, 4, -1]]).all():
        return None
    if np.min(typed[:, [0, 4, -1]]) <= 0 or np.min(imaged[:, [0, 4, -1]]) <= 0:
        return None
    cutoff = np.log(typed[:, 4])
    ends = np.log(typed[:, -1])
    common = logsumexp(cutoff, axis=1) - np.log(2)
    baseline = np.log(typed[:, 0])
    placebo = dict(total=float(double(logsumexp(cutoff, axis=-1)-logsumexp(baseline, axis=-1))),
                   typed=double(cutoff-baseline).tolist(),
                   area=float(double(np.log(imaged[:, 4] / imaged[:, 0]))))
    return cutoff, common, ends - cutoff, np.log(imaged[:, -1] / imaged[:, 4]), placebo


def prepare(log_count, members):
    model = fit(log_count, members)
    empirical = np.diff(log_count[:, :8], axis=0)
    correction = age_residual(log_count, members, model["age"]) if len(members) == 2 else None
    return model, empirical, correction


def phase(z, actions, offset, method, fits, held, members):
    model, empirical, correction = fits
    state = z.copy()
    for interval, action in enumerate(np.repeat(actions, 2), offset):
        lo, hi = TIMES[interval:interval+2]
        age_term = (hi**2-lo**2)/56 - (hi-lo)/2
        if method == "direct":
            if len(members) == 1:
                state += empirical[interval, action, members[0]]
            else:
                state += direct_increments_from_grid(empirical, members, held)[interval, action]
            continue
        if method in ("constant", "age"):
            coeff = model[method][action]
            state += coeff[0]*(hi-lo) + coeff[1]*age_term
            continue
        if interval % 2 == 0:
            cached = composition(state)
        if method.startswith("age_"):
            ref, slope = correction[action]
            center, coeff = ref[interval], model["age"][action]
        else:
            coeff = model["feedback"][action]
            center, slope = .5, coeff[1]

        def velocity(t, s):
            frac = cached if method.endswith("snapshot") else composition(s)
            base = coeff[0] + coeff[1]*(t/28-.5) if method.startswith("age_") else coeff[0]
            return base + slope*(frac-center)

        solution = solve_ivp(velocity, (lo, hi), state, rtol=1e-9, atol=1e-10)
        if not solution.success:
            raise ValueError(solution.message)
        state = solution.y[:, -1]
    return state


def direct_increments_from_grid(empirical, members, held):
    left, right = members
    u = (held-left) / (right-left)
    return (1-u)*empirical[:, :, left] + u*empirical[:, :, right]


def branch(values):
    return values[:, 1] - values[:, 0]


def double(values):
    return branch(values)[1] - branch(values)[0]


def growth(cut, typed):
    p = cut - logsumexp(cut, axis=-1, keepdims=True)
    return logsumexp(p + typed, axis=-1)


def decompose(actual_cut, common, typed):
    observed = double(growth(actual_cut, typed))
    references = np.array([[branch(growth(common[h][None, None], typed[k:k+1]))[0]
                            for k in range(2)] for h in range(2)])
    pooled = references[1, 1] - references[0, 0]
    split = observed - pooled
    mixed = ((references[1, 0] - references[0, 0]) + (references[1, 1] - references[0, 1])) / 2.
    motion = pooled - mixed
    check = (references[0, 1]-references[0, 0] + references[1, 1]-references[1, 0]) / 2.
    np.testing.assert_allclose([motion, sum((split, mixed, motion))], [check, observed], atol=1e-12, rtol=0)
    return dict(sister_cut=float(split), readout=float(mixed), kinetics=float(motion))


def set_mixture(state, log_odds):
    mass = logsumexp(state)
    normalizer = np.logaddexp(0., log_odds)
    return mass + np.array([-normalizer, log_odds-normalizer])


def run_case(fits, predictions, empirical, dose, history, mixes, routes, members, origin, truth):
    actual_cut, observed_cut, typed_truth, area_truth, placebo = truth
    real_y = growth(actual_cut, typed_truth)
    decomp = decompose(actual_cut, observed_cut, typed_truth)
    out = dict(total_truth=float(double(real_y)), typed_truth=double(typed_truth).tolist(),
               area_truth=float(double(area_truth)), decomposition=decomp, score={}, cut={},
               observed_composition=composition(observed_cut).tolist(), before_suffix=placebo)
    action = np.array([[1, 1], [dose, dose]])

    def save(name, z, g):
        total = growth(z[:, None, :], g)
        assigned = []
        for h, row in enumerate(total):
            chosen = np.isclose(row, row.min(), rtol=0, atol=1e-10)
            assigned.append([real_y[h, chosen].mean() - real_y[h].min(),
                             area_truth[h, chosen].mean() - area_truth[h].min()])
        out["score"][name] = dict(total=float(double(total)), typed=double(g).tolist(),
                                  factual=float(np.mean((total-real_y)**2)),
                                  proposed_regret=np.mean(assigned, axis=0).tolist(),
                                  choices=[float(branch(total)[i]) for i in range(2)])
        predictions[name] = (total.tolist(), g.tolist())

    for method in MODES:
        if method.startswith("age_") and len(members) != 2:
            continue
        cut = np.stack([phase(z, [h, h], 0, method, fits[:3], m, members)
                        for z, m, h in zip(origin, mixes, history)])
        out["cut"][method] = composition(cut).tolist()
        if method == "direct" and len(members) == 2:
            for m in set(mixes):
                np.testing.assert_allclose(direct_increments_from_grid(empirical, members, m),
                                           direct_increments(fits[3], members, m), atol=1e-12, rtol=0)
        birth = origin[:, 1]-origin[:, 0]
        logit = cut[:, 1]-cut[:, 0]
        contexts = {
            "open": cut,
            "skip": np.stack([set_mixture(z, l) for z, l in zip(cut, birth)]),
            "swap": np.stack([set_mixture(z, l) for z, l in zip(cut, logit[::-1])]),
            "swap_increment": np.stack([set_mixture(z, l) for z, l in zip(cut, birth + (logit-birth)[::-1])]),
            "updated": observed_cut,
        }
        motion = {}
        for mode, z in contexts.items():
            increments = np.stack([[phase(v, a, 4, method, fits[:3], m, members)-v for a in action]
                                   for v, m in zip(z, mixes)])
            motion[mode] = increments
            save(method+"_"+mode, z, increments)
        if method != "direct":
            save(method+"_readout_swap", contexts["swap"], motion["open"])
            save(method+"_kinetic_swap", cut, motion["swap"])
        if method in ("constant", "age"):
            g = motion["open"]
            np.testing.assert_allclose(double(g), 0, atol=1e-12, rtol=0)
    return out


def aggregate(records):
    p = {}
    for system in CALIBRATION:
        p[system] = {}
        for scope in ("history", "seed"):
            rs = [r for r in records if r["system"] == system and r["scope"] == scope]
            if not rs:
                continue
            targets = np.array([r["total_truth"] for r in rs])
            typed = np.array([r["typed_truth"] for r in rs])
            base = np.mean(targets**2)
            d = {key: float(np.mean([r["decomposition"][key]*r["total_truth"] for r in rs])/base)
                 for key in rs[0]["decomposition"]}
            methods = {}
            for name in rs[0]["score"]:
                y, t, f, regret, choices = (np.asarray([r["score"][name][key] for r in rs])
                                          for key in ("total", "typed", "factual", "proposed_regret", "choices"))
                methods[name] = dict(total_double_rmse=float(np.sqrt(np.mean((y-targets)**2))),
                    typed_double_rmse=float(np.sqrt(np.mean((t-typed)**2))),
                    factual_rmse=float(np.sqrt(np.mean(f))), regret=regret.mean(0).tolist(),
                    nonzero_direction=float(np.mean(np.sign(y) == np.sign(targets))),
                    action_directions=choices.tolist())
            placebo = {k: float(np.sqrt(np.mean(np.asarray([r["before_suffix"][k] for r in rs])**2)))
                       for k in ("total", "typed", "area")}
            p[system][scope] = dict(cases=len(rs), doses={key:sum(r["dose"] == key for r in rs)
                                                                for key in (2, 3, 4)},
                null_total_rmse=float(np.sqrt(base)), null_typed_rmse=float(np.sqrt(np.mean(typed**2))),
                observed_area_total_direction=float(np.mean(np.sign(targets) == np.sign([r["area_truth"] for r in rs]))),
                signed_shares=d, before_suffix_rms=placebo, methods=methods)
    return p


def run(args):
    meta = json.loads((args.data / "unique-scores.json").read_text())
    records, full, weights = [], [], {}
    with np.load(args.data / "predictions.npz", allow_pickle=False) as f:
        for name in CALIBRATION:
            counts, area = f[name+".counts"], f[name+".area"]
            log_count = np.log(counts)
            seed = np.log(np.nanmean(counts[0, :8], axis=0))
            weights[name+"_initial_log_count"] = seed
            excluded = {i-1 for i in meta[name]["excluded_one_based"]}
            cache = {}
            for scope, d, hist, mix, r in cases(excluded):
                truth = read_inputs(counts, area, r, mix)
                if truth is None:
                    continue
                members = tuple(i for i in range(3) if i not in mix)
                if members not in cache:
                    cache[members] = prepare(log_count, members) + (log_count,)
                    key = name+"_train"+"".join(str(i) for i in members)
                    fit_record = cache[members]
                    weights.update({key+"_"+k: v for k, v in fit_record[0].items()})
                    if fit_record[2] is not None:
                        baseline, slope = zip(*fit_record[2])
                        weights[key+"_age_residual_baseline"] = np.asarray(baseline)
                        weights[key+"_age_residual_slope"] = np.asarray(slope)
                fit_record = cache[members]
                paths = {}
                q = run_case(fit_record, paths, fit_record[1], d, hist, mix, r, members, seed[mix], truth)
                parameters = dict(system=name, scope=scope, dose=d, prefix=hist,
                                  mixes=mix, routes=r, training=list(members))
                records.append(dict(parameters, **q))
                full.append(dict(parameters, predictions=paths))
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "weights.npz", **weights)
    (args.out / "predictions.json").write_text(json.dumps(full, allow_nan=False) + "\n", encoding="utf8")
    (args.out / "summary.json").write_text(json.dumps(dict(results=aggregate(records), cases=records), indent=2,
                                                       allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
