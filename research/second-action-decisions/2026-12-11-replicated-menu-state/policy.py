"""Separate saved composition, real cut updates and physically supported choice gains."""

from itertools import combinations
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.special import expit, logsumexp

from composition import TIMES, schedules
from functional_feedback import fit, direct_increments, step
from support import METRICS, outcomes, read_panel


METHODS = ("age", "direct", "fixed", "snapshot", "feedback", "swap_increment",
           "skip_increment", "observed_size", "observed_full", "observed_direct", "common_menu")
COMPARISONS = (("feedback", "swap_increment"), ("feedback", "skip_increment"),
               ("observed_full", "feedback"), ("observed_full", "observed_size"),
               ("observed_full", "observed_direct"), ("feedback", "direct"),
               ("feedback", "common_menu"), ("observed_full", "common_menu"))


def integrate(state, route, params, direct, mode, first, last):
    """One cached state, then the same segment solver for any continuation."""
    plan = schedules()[route]
    result = [np.array(state)]
    for j in range(first, last):
        a, b, action = TIMES[j], TIMES[j+1], plan[j//2]
        if mode == "direct":
            new = result[-1] + direct[j, action]
        else:
            base = "feedback" if mode in ("snapshot", "feedback") else mode
            segment = expit(result[-1][1] - result[-1][0]) if j == first or j % 2 == 0 else segment
            raw = "frozen" if mode == "snapshot" else mode
            new = step(result[-1], a, b, params[base][action], raw, segment, None)
        result.append(new)
    return np.stack(result)


def logits(n, logit):
    out = logsumexp(n) - np.logaddexp(0, [logit, -logit])
    np.testing.assert_allclose(out[1] - out[0], logit, atol=1e-13)
    return out


def argmin_weights(x):
    tied = np.isclose(x, x.min(), rtol=0, atol=1e-10)
    return tied / tied.sum()


def regret(y, choice):
    return choice @ y-y.min(axis=0)


def envelope(lower, upper, c):
    return (np.maximum(c, 0)@lower+np.minimum(c, 0)@upper,
            np.maximum(c, 0)@upper+np.minimum(c, 0)@lower)


def evaluate(panel):
    rows, weights = [], {}
    for line, (raw, area, menus, _) in panel.items():
        true_all = outcomes(raw, area)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            count = np.nanmean(raw, axis=3)
        log_count = np.log(count)
        origins = np.log(np.nanmean(count[0, :8], axis=0))
        for i in range(len(origins)):
            tr = [k for k in range(len(origins)) if k!=i]
            params = fit(log_count, tr)
            direct = direct_increments(log_count, tr, i)
            wins = weights.setdefault(f"{line}_{i}", {})
            wins.update(params)
            wins["direct"] = direct
            for menu in menus:
                route = menu[0]
                methods = {"fixed": "constant", "age": "age", "direct": "direct",
                           "snapshot": "snapshot", "feedback": "feedback"}
                cut = {name: integrate(origins[i], route, params, direct, mode, 0, 4)[-1]
                       for name, mode in methods.items()}
                own = cut["feedback"]
                logit_origin = origins[i, 1]-origins[i, 0]
                alternate = (i+1) % len(origins)
                new = integrate(origins[alternate], route, params, direct, "feedback", 0, 4)[-1]
                d = (new[1]-new[0])-(origins[alternate, 1]-origins[alternate, 0])
                cut["skip_increment"] = logits(own, logit_origin)
                cut["swap_increment"] = logits(own, logit_origin+d)
                for name in ("skip_increment", "swap_increment"):
                    methods[name] = "feedback"
                    np.testing.assert_allclose(logsumexp(cut[name]), logsumexp(own), atol=1e-13)
                for slot in range(3):
                    obs = raw[4, route, i, slot]
                    idx = [q for q in range(3) if q!=slot]
                    y = true_all[menu, i][:, idx]
                    if not np.isfinite(obs).all() or not np.isfinite(y).all():
                        continue
                    cut["observed_full"] = np.log(obs)
                    cut["observed_direct"] = cut["observed_full"]
                    cut["observed_size"] = logits(cut["observed_full"], own[1]-own[0])
                    modes = methods | {"observed_full":"feedback", "observed_size":"feedback",
                                       "observed_direct":"direct"}
                    actual = y.mean(axis=1)
                    low, high = y.min(axis=1), y.max(axis=1)
                    lower, upper = [], []
                    pred, states = {}, {}
                    for name, mode in modes.items():
                        state = cut[name]
                        end = np.stack([integrate(state, b, params, direct, mode, 4, 8) for b in menu])
                        np.testing.assert_allclose(end[:, 0], np.broadcast_to(state,end[:, 0].shape), atol=1e-13)
                        states[name] = end
                        pred[name] = logsumexp(end[:, -1], axis=-1)-logsumexp(state)
                    pred["common_menu"] = np.nanmean(true_all[menu][..., 0][:, tr], axis=(1,2))
                    assert set(pred) == set(METHODS)
                    chooser = {k:argmin_weights(v) for k,v in pred.items()}
                    for a,b in COMPARISONS:
                        lo, hi = envelope(low, high, chooser[a]-chooser[b])
                        lower.append(lo)
                        upper.append(hi)
                    rows.append(dict(line=line, mix=i, prefix=route, routes=menu, slot=slot,
                                     actual=actual, low=low, high=high, predictions=pred, paths=states,
                                     interval_lower=np.stack(lower), interval_upper=np.stack(upper),
                                     decisions=chooser))
    return rows, weights


def summary(rows):
    report = {}
    for line in sorted({r["line"] for r in rows}):
        subset = [r for r in rows if r["line"]==line]
        keys = sorted({(r["mix"],r["prefix"]) for r in subset})
        by_menu = [[r for r in subset if (r["mix"],r["prefix"])==k] for k in keys]
        metrics, comparison = {}, {}
        for name in METHODS:
            losses = [np.mean([regret(r["actual"], r["decisions"][name]) for r in menu], axis=0)
                      for menu in by_menu]
            rmse = [np.mean([np.mean([(r["predictions"][name][a]-r["predictions"][name][b]-
                   r["actual"][a,0]+r["actual"][b,0])**2 for a,b in combinations(range(len(r["routes"])),2)])
                    for r in menu]) for menu in by_menu]
            metrics[name] = dict(regret=dict(zip(METRICS,np.mean(losses, axis=0))),
                                 branch_rmse=float(np.sqrt(np.mean(rmse))))
        for j,(a,b) in enumerate(COMPARISONS):
            study = []
            for menu in by_menu:
                lo = np.mean([r["interval_lower"][j] for r in menu], axis=0)
                hi = np.mean([r["interval_upper"][j] for r in menu], axis=0)
                flags = [np.max(np.abs(r["decisions"][a]-r["decisions"][b]))>1e-12 for r in menu]
                study.append((lo,hi,any(flags)))
            # Different rotations reuse wells. The average of their marginal ranges is conservative.
            all_lo, all_hi = (np.stack([r[j] for r in study]) for j in (0,1))
            better, worse = all_hi < -1e-12, all_lo > 1e-12
            comparison[f"{a}_vs_{b}"] = dict(changed_menus=sum(r[2] for r in study),
                guaranteed_better=better.sum(axis=0), guaranteed_worse=worse.sum(axis=0),
                robust_pareto_better=int(((all_hi <= 1e-12).all(axis=1)&better.any(axis=1)).sum()),
                robust_conflict=int((better.any(axis=1)&worse.any(axis=1)).sum()),
                macro_difference_bounds=[all_lo.mean(0),all_hi.mean(0)])
        report[line] = dict(n_menus=len(keys), rotations=len(subset), methods=metrics, comparisons=comparison)
    return report


def encode(value):
    if isinstance(value,(np.ndarray,np.generic)):
        return value.tolist()
    raise TypeError(type(value))


def main(source, output):
    rows, weights = evaluate(read_panel(source))
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary",summary(rows)), ("complete",rows), ("weights",weights)):
        (output/f"{name}.json").write_text(json.dumps(value,allow_nan=False,default=encode,
                                            indent=2 if name=="summary" else None)+"\n")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:3]))
