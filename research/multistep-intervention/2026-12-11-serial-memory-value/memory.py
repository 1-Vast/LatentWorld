"""Compare cumulative and last-pulse-only saved states on real continuation menus."""
from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from branch_fit import menus
from serial_flow import balance, evolve, fit_ridge, flow_features, load
from shape import H, position

ALPHAS = (.0001, .001, .01, .1, 1.)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def regret(benefit, forecast, cost):
    return np.abs(benefit-cost) * ((benefit > cost) != (forecast > cost))


def integrated(benefit, forecast, ceiling):
    a, b = np.clip(benefit, 0, ceiling), np.clip(forecast, 0, ceiling)
    return np.abs((b-a)*((a+b)/2-benefit)) / ceiling


def cached_states(c, prefix, cut, rate):
    full = evolve(replace(c, pulse=prefix), [cut], rate)[0]
    last = full.copy()
    last[3] = evolve(replace(c, pulse=prefix[-1:]), [cut], rate)[0, 3]
    zero = full.copy()
    zero[3] = 0
    return dict(full=full, last=last, zero=zero)


def clock_map(c, prefix, redose, evaluation):
    t = (evaluation-redose[0])/24
    dose = c.dose
    last_on, last_off = prefix[-1]
    age = (redose[0]-last_off)/24
    exposure = max(0, min(evaluation, redose[1])-redose[0])/24
    post = max(0, evaluation-redose[1])/24
    return np.asarray([dose*exposure, dose*post, dose*min(t, 1), dose*exposure*age,
                       dose*exposure*c.growth, dose*exposure*(last_off-last_on)/24, dose*post*age])


def features(c, prefix, redose, cut, times, models, lines, retain=False):
    output, saved = {}, {}
    for variant in ("linear", "mode", "feedback"):
        rate = models[variant]["config"]
        states = cached_states(c, prefix, cut, rate)
        if retain:
            saved[variant] = states
        for name, z in states.items():
            exposed = evolve(replace(c, pulse=prefix+(redose,)), times, rate, start=cut, state=z)
            stopped = evolve(replace(c, pulse=prefix), times, rate, start=cut, state=z)
            if name == "full":
                np.testing.assert_allclose(exposed, evolve(replace(c, pulse=prefix+(redose,)), times, rate),
                                           atol=1e-9, rtol=0)
            output[f"{variant}_{name}"] = flow_features(c, np.zeros_like(times), exposed-stopped, variant, lines)
    output["clock"] = np.stack([clock_map(c, prefix, redose, end) for end in times])
    return (output,saved) if retain else output


def training(items, models, lines):
    rows = []
    for m in menus(items):
        cut_at = m["decision"]
        redose = m["on"][-1]
        prefix = m["on"][:-1]
        assert len(prefix) == 1
        for horizon in H:
            arms = [[], []]
            design = []
            clocks = set()
            for c, arm, ti, _ in m["rows"]:
                k = c.time.searchsorted(ti[0])
                p = np.argmin(abs(c.time-cut_at-horizon))
                t = c.time[p]
                if p <= k or t > 360 or abs(t-cut_at-horizon) > 5:
                    continue
                if arm == 0 and len(c.pulse) > 1 and c.pulse[1][0] <= t:
                    continue
                arms[arm].append(c.count[p]-c.count[k])
                clocks.add((ti[0], t))
                design.append(features(c, prefix, redose, ti[0], c.time[[p]], models, lines))
            if min(map(len, arms)) < 6:
                continue
            assert len(clocks) == 1
            report = {k: np.concatenate([d[k] for d in design]).mean(0) for k in design[0]}
            for variant in ("linear", "mode", "feedback"):
                np.testing.assert_array_equal(report[variant+"_full"], report[variant+"_last"])
            rows.append(dict(plate=m["plate"], decision=cut_at, horizon=float(horizon), actual=float(np.mean(arms[1])-np.mean(arms[0])),
                             arms=list(map(len,arms)), features=report))
    return rows


def fit_models(rows):
    plate = np.array([r["plate"] for r in rows])
    menu = np.array([str(r["plate"])+"/"+str(r["decision"]) for r in rows])
    raw_group_weight = np.array([1/np.sum(menu==m) for m in menu])
    y = np.array([r["actual"] for r in rows])
    chosen = {}
    for label in ("linear_full", "mode_full", "feedback_full", "mode_zero", "feedback_zero", "clock"):
        x = np.array([r["features"][label] for r in rows])
        active = np.max(np.abs(x), axis=0) > 1e-10
        score = []
        for lam in ALPHAS:
            loss = []
            for gp in sorted(set(plate)):
                test = plate == gp
                weight = balance(plate[~test], raw_group_weight[~test])
                coef = fit_ridge(x[~test][:,active], y[~test], weight, lam)
                loss.append(np.average((x[test][:,active] @ coef - y[test])**2, weights=raw_group_weight[test]))
            score.append(float(np.mean(loss)))
        lam = ALPHAS[np.argmin(score)]
        weights = balance(plate, raw_group_weight)
        beta = np.zeros(len(active))
        beta[active] = fit_ridge(x[:,active], y, weights, lam)
        chosen[label] = dict(alpha=lam, cv_mse=score, coefficients=beta.tolist(), parameters=int(active.sum()))
    return y, chosen


def deep(items, raw_menu, shape_menu, corrected, models, lines, fits):
    group = [raw_menu["stop_pulses"], raw_menu["redose_pulses"]]
    selected = sorted([c for c in items if c.plate == raw_menu["plate"] and len(c.pulse) in group], key=lambda c: c.well)
    source = next(c for c in selected if len(c.pulse)==group[1])
    prefix, redose = source.pulse[:-1], source.pulse[-1]
    out = []
    states = []
    for c in selected:
        _, cut_idx, idx = position(c, raw_menu["cut_h"])
        cut, times = c.time[cut_idx], c.time[idx]
        assert cut < redose[0]
        f, z = features(c, prefix, redose, cut, times, models, lines, retain=True)
        states.append({"well":c.well,"saved":{tag:{p:v.tolist() for p,v in x.items()} for tag,x in z.items()}})
        out.append({name: v @ fits[name if name in fits else name.rsplit("_",1)[0]+"_full"]["coefficients"]
                    for name,v in f.items()})
        for tag in ("mode","feedback"):
            out[-1][tag+"_zero_fixed"] = f[tag+"_zero"] @ fits[tag+"_full"]["coefficients"]
        out[-1].pop("linear_zero")
    scores = {m: np.array([d[m] for d in out]).mean(0) for m in out[0]}
    np.testing.assert_allclose(scores["linear_full"], scores["linear_last"], atol=1e-12, rtol=0)
    assert (np.asarray(H)==np.asarray(shape_menu["h"])).all()
    scores["archive_open"] = np.asarray(shape_menu["scores"]["paired_linear"]["branch"])
    scores["archive_same_input_direct"] = np.asarray(shape_menu["scores"]["paired_direct"]["branch"])
    scores["archive_updated_direct"] = np.asarray(shape_menu["scores"]["direct_updated"]["branch"])
    actual = dict(raw=np.asarray(shape_menu["truth_branch"]),
                  raw_matched=np.asarray(corrected["main"]["raw_log_branch"]),
                  author=np.asarray(corrected["main"]["corrected_log_branch"]))
    return dict(plate=raw_menu["plate"], depth=len(prefix), horizon=H.tolist(), actual=actual, forecasts=scores,
                cached=states, well_count=shape_menu["well_count"], predictions=out)


def summarize(items, C):
    by_plates = {}
    for plate in sorted({m["plate"] for m in items}):
        group = sorted([m for m in items if m["plate"] == plate],key=lambda m:m["depth"])
        assert len(group)==2
        rows = {}
        for t in group[0]["actual"]:
            actual = np.stack([g["actual"][t] for g in group])
            scores = {}
            for name in group[0]["forecasts"]:
                p = np.stack([g["forecasts"][name] for g in group])
                error = p-actual
                scores[name] = dict(
                    branch_mae=float(np.abs(error).mean()),
                    depth_difference_mae=float(np.abs(np.diff(error,axis=0)).mean()),
                    regret_zero=float(regret(-actual,-p,0).mean()),
                    regret_fixed=float(regret(-actual,-p,C/2).mean()),
                    regret_integrated=float(integrated(-actual,-p,C).mean()),
                    picks_at_fixed=int((-p>C/2).sum()),
                )
            scores["always_stop"] = dict(regret_fixed=float(regret(-actual,-np.inf,C/2).mean()),
                                         regret_integrated=float(integrated(-actual,-np.inf,C).mean()))
            scores["always_redose"] = dict(regret_fixed=float(regret(-actual,np.inf,C/2).mean()),
                                           regret_integrated=float(integrated(-actual,np.inf,C).mean()))
            scores["oracle"] = dict(picks_at_fixed=int((-actual>C/2).sum()))
            rows[t] = scores
        by_plates[plate] = rows
    return by_plates


def run(parent, shape_dir, out):
    ds = load(parent/"panels/howard_trajectories.npz")
    train, test = ([c for c in ds if c.split == tag] for tag in ("train","test"))
    assert not ({c.plate for c in train} & {c.plate for c in test})
    old = read_json(parent/"runs/frozen/summary.json")
    models, lines = old["models"], old["lines"]
    fit_inputs = training(train, models, lines)
    y, fits = fit_models(fit_inputs)
    ceiling = float(np.quantile(-y[y<0], .9))
    menus_ = read_json(parent/"panels/manifest.json")["menus"]
    shape = read_json(shape_dir/"results/primary/scores.json")["menus"]
    corrected = read_json(shape_dir/"results/correction/corrected.json")["menus"]
    tests = []
    for raw in menus_:
        m, = [x for x in shape if x["plate"]==raw["plate"] and x["history_pulses"]==raw["stop_pulses"]]
        b, = [x for x in corrected if x["plate"]==raw["plate"] and x["history"]==raw["stop_pulses"]]
        tests.append(deep(test, raw, m, b, models, lines, fits))
    meta = {k:v for k,v in zip(("train_rows","fits","threshold_ceiling","fixed_cost","by_plate"),
                               (fit_inputs, fits, ceiling, ceiling/2, summarize(tests,ceiling)))}
    def convert(value):
        if isinstance(value,np.ndarray):
            return value.tolist()
        raise TypeError(type(value))
    out.mkdir(exist_ok=True,parents=True)
    (out/"scores.json").write_text(json.dumps(meta,default=convert,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (out/"predictions.json").write_text(json.dumps(tests,default=convert,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("serial", "shape", "out"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    run(args.serial,args.shape,args.out)
