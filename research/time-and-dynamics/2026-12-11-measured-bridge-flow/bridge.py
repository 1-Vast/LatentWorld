"""Hold the latent state and continuous dynamics fixed across training objectives."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import expm
from scipy.optimize import least_squares

from transfer import match


H = (4, 9, 24, 48, 56, 80)
OBJECTIVES = ("endpoint_4", "linear_bridge_4", "endpoint_1", "measured_bridge")
NODES = (0.5-0.5/np.sqrt(3.0), 0.5+0.5/np.sqrt(3.0))


@dataclass
class Field:
    name: str
    track: np.ndarray
    state: np.ndarray
    pulse: np.ndarray
    onset: int


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def panel(path, prefix="", name=None, onset=None):
    with np.load(path, allow_pickle=False) as f:
        y, pulse, time, track = [f[prefix+k] for k in ("y", "light", "time", "track")]
    assert np.all(np.diff(time) == 1) and len(np.unique(track)) == len(track)
    assert set(np.unique(pulse)) <= {False, True}
    first = int(np.flatnonzero(pulse)[0]) if onset is None else onset
    h = y[:, first-11:first]
    ready = np.isfinite(h).sum(axis=1) >= 5
    y, track = y[ready], track[ready]
    y = y-np.nanmedian(h[ready], axis=1)[:, None]
    slow = np.pad(sliding_window_view(y, 4, axis=1).mean(2), ((0, 0), (4, 0)), constant_values=np.nan)
    slope = np.full_like(y, np.nan)
    slope[:, 4:] = slow[:, :y.shape[1]][:, 4:]-y[:, 4:]
    return Field(name or path.stem, track, np.stack((y, slope), axis=2), pulse.astype(bool), first)


def complete_rows(*arrays):
    joint = np.concatenate(arrays, axis=-1)
    return joint.reshape(-1, joint.shape[-1])[np.isfinite(joint).all(axis=-1).ravel()]


def moment(x, y):
    features = np.column_stack((x, np.ones(len(x)), y))
    return features.T@features/len(features)


def for_edges(z, dt, velocity):
    a, b = z[:, :2], z[:, 2:]
    y = (b-a)/dt
    if velocity:
        return np.mean([moment(a+u*(b-a), y) for u in NODES], axis=0)
    return moment(a, y)


def training_stats(field):
    z, p = field.state, field.pulse
    cut = np.arange(field.onset, len(p)-4, 4)
    clean = cut[~sliding_window_view(p, 4)[cut+1].any(axis=1)]
    blocks = z[:, clean[:, None]+np.arange(5)]
    solid = blocks[np.isfinite(blocks).all(axis=(2, 3))]
    coarse = np.concatenate((solid[:, 0], solid[:, -1]), axis=1)
    fine = np.concatenate((solid[:, :-1], solid[:, 1:]), axis=2).reshape(-1, 4)
    action = np.flatnonzero(p & (np.arange(len(p)) > 0))
    impulse = complete_rows(z[:, action-1], z[:, action])
    moments = {f"endpoint_{h}": for_edges(r, h, False) for h, r in ((4, coarse), (1, fine))}
    moments["linear_bridge_4"] = for_edges(coarse, 4, True)
    moments["measured_bridge"] = for_edges(fine, 1, True)
    moments["pulse"] = for_edges(impulse, 1, False)
    volumes = dict(four_minute=len(coarse), measured_one_minute=len(fine), pulse=len(impulse))
    return moments, volumes


def make_factor(moms, scale):
    s = np.r_[scale, 1., scale]
    cov = np.mean(moms, axis=0)/np.outer(s, s)
    u, v = np.linalg.eigh(cov)
    return np.sqrt(np.maximum(u, 0.))[:, None]*v.T


def system(theta, feedback):
    q = np.array([[np.exp(theta[0]), 0.], [theta[2], np.exp(theta[1])]])
    a = np.array([[0., theta[3]], [-theta[3], 0.]])-q@q.T-.003*np.eye(2)
    b = theta[4:6]
    kick = theta[6:8]
    gain = .18*np.tanh(theta[8:].reshape(2, 2)) if feedback else np.zeros((2, 2))
    f = np.zeros((3, 3))
    f[:2] = np.column_stack((a, b))
    return f, kick, gain


def operator(theta, feedback, h=1.):
    g, kick, gain = system(theta, feedback)
    step = expm(h*g)
    action = np.eye(3)
    action[:2, :2] += gain
    action[:2, 2] = kick
    return step, step@action


def fit(mom, pulse, objective, feedback):
    width = 12 if feedback else 8
    center = np.r_[-1.8, -1.8, 0., 0., np.zeros(width-4)]
    bounds = (np.r_[-3.8, -3.8, -.6, -.6, np.full(width-4, -2.)],
              np.r_[-.2, -.2, .6, .6, np.full(width-4, 2.)])
    eye = np.eye(3)[:2]
    vel = "bridge" in objective
    h = 4. if objective.endswith("_4") else 1.

    def residual(theta):
        generator = system(theta, feedback)[0]
        quiet = generator[:2] if vel else (expm(h*generator)[:2]-eye)/h
        event = operator(theta, feedback)[1][:2]-eye
        d = mom@np.vstack((quiet.T, -np.eye(2)))
        e = pulse@np.vstack((event.T, -np.eye(2)))
        return np.r_[np.sqrt(.75)*d.ravel(), .5*e.ravel(), .006*(theta-center)]

    solution = least_squares(residual, center, bounds=bounds, max_nfev=450, xtol=1e-9, gtol=1e-9)
    assert solution.success
    step = operator(solution.x, feedback)
    return step, solution.x, float(np.sum(solution.fun**2))


def direct_stats(field):
    z, p = field.state, field.pulse
    out = {}
    for h in H:
        t = np.arange(field.onset-1, len(p)-h, 4)
        known = sliding_window_view(p, h)[t+1]
        start = z[:, t]
        target = z[:, t+h, :1]-start[:, :, :1]
        zc = np.concatenate((start, np.broadcast_to(known, (len(z), *known.shape))), axis=2)
        rows = complete_rows(zc, target)
        out[h] = moment(rows[:, :-1], rows[:, -1:])
    return out


def direct_model(train):
    weights = {}
    for h in H:
        data = np.mean([s[h] for s in train], axis=0)
        mu, mu_y = data[:-2, -2], data[-1, -2]
        covariance = data[:-2, :-2]-np.outer(mu, mu)
        scale = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
        b = np.linalg.solve(covariance/np.outer(scale, scale)+.01*np.eye(len(mu)),
                            (data[:-2, -1]-mu*mu_y)/scale)/scale
        weights[h] = np.r_[b, mu_y-mu@b]
    return weights


def advance(state, actions, ops):
    current = np.column_stack((state, np.ones(len(state))))
    out = []
    for event in actions:
        current = current@ops[int(event)].T
        out.append(current[:, :2])
    return np.stack(out, axis=1)


def direct(state, actions, theta):
    h = len(actions)
    pred = state@theta[h][:2]+actions@theta[h][2:-1]+theta[h][-1]
    return state[:, 0]+pred


def fit_all(indices, fields, cache):
    scale = np.sqrt(np.mean([np.nanmean(fields[n].state**2, axis=(0, 1)) for n in indices], axis=0))
    assert (scale > 1e-5).all()
    sources = [cache[n][0] for n in indices]
    event = make_factor([m["pulse"] for m in sources], scale)
    models, weights = {}, dict(scale=scale)
    for objective in OBJECTIVES:
        fitted_moment = make_factor([m[objective] for m in sources], scale)
        for fb in (False, True):
            name = objective+("_feedback" if fb else "")
            models[name], weights[name], _ = fit(fitted_moment, event, objective, fb)
    dm = direct_model([cache[n][1] for n in indices])
    weights.update({f"direct_{h}": b for h, b in dm.items()})
    return scale, models, dm, weights


def predict_all(state, actions, scale, models, dm):
    hs = np.array([h for h in H if h <= len(actions)])
    preds = {}
    for name, ops in models.items():
        trajectory = advance(state/scale, actions, ops)
        if len(actions) >= 48:
            stitched = advance(trajectory[:, 23], actions[24:], ops)
            np.testing.assert_allclose(stitched, trajectory[:, 24:], atol=1e-11, rtol=0.)
        preds[name] = trajectory[:, hs-1, 0]*scale[0]
    preds["direct"] = np.column_stack([direct(state, actions[:h], dm) for h in hs])
    preds["persistence"] = np.broadcast_to(state[:, :1], (len(state), len(hs)))
    return preds


def metric(diff):
    return np.sqrt(np.mean(np.square(diff), axis=0)).tolist()


def factual(f, scale, models, dm, archive, key):
    sums = {}
    for i in range(f.onset-1, len(f.pulse)-80, 17):
        y = f.state[:, i+np.asarray(H), 0]
        z = f.state[:, i]
        mask = np.isfinite(z).all(axis=1) & np.isfinite(y).all(axis=1)
        if not mask.any():
            continue
        a = f.pulse[i+1:i+81]
        result = predict_all(z[mask], a, scale, models, dm)
        p = f.state[mask, i+24]
        use = np.isfinite(p).all(1)
        for name, val in result.items():
            sums.setdefault(name, []).append(val-y[mask])
        archive[f"{key}_{i}_truth"] = y[mask]
        archive.update({f"{key}_{i}_{n}": v for n,v in result.items()})
        if use.any():
            observed = y[mask][use][:, [-1]]
            updated = {n: advance(p[use]/scale,a[24:],op)[:, [-1], 0]*scale[0]
                       for n,op in models.items()}
            updated["direct"] = direct(p[use],a[24:],dm)[:, None]
            for name, val in updated.items():
                sums.setdefault(name+"_updated", []).append(val-observed)
            for name, val in result.items():
                sums.setdefault(name+"_open_same_rows", []).append(val[use,-1:]-observed)
            archive[f"{key}_{i}_updated_truth"] = observed
            archive[f"{key}_{i}_roots_matching_updated"] = use
            archive.update({f"{key}_{i}_{n}_updated": v for n,v in updated.items()})
    assert sums
    scores = {m: metric(np.concatenate(v)) for m,v in sums.items() if any(len(a) for a in v)}
    return dict(scores=scores, windows=len(sums["direct"]), cell_windows=sum(map(len, sums["direct"])))


def branch(f, scale, models, dm, archive, key):
    sums, count = {}, 0
    for t, sham, gap in match(np.flatnonzero(f.pulse), len(f.pulse)-1):
        if abs(t-sham) < 21:
            continue
        z0, z1 = f.state[:, t-1], f.state[:, sham-1]
        y0 = f.state[:, t-1+np.array([4, 9]), 0]
        y1 = f.state[:, sham-1+np.array([4, 9]), 0]
        legit = np.isfinite(np.column_stack([z0,z1,y0,y1])).all(axis=1)
        if not legit.any():
            continue
        truth = (y0[legit]-z0[legit,:1])-(y1[legit]-z1[legit,:1])
        base = np.concatenate([z0[legit],z1[legit]])
        action = np.zeros(9,dtype=bool)
        a = predict_all(base, action, scale, models, dm)
        action[0] = True
        b = predict_all(base, action, scale, models, dm)
        for name in a:
            mean = (b[name]-a[name]).mean(0)
            sums.setdefault(name,[]).append(mean-truth.mean(0))
            archive[f"{key}_pulse_{t}_{name}"] = mean
        archive[f"{key}_pulse_{t}_truth"] = truth.mean(0)
        count += 1
    return dict(scores={m: metric(v) for m,v in sums.items()}, pairs=count)


def binary(f0, f1, scale, models, dm, archive, key):
    t = int(np.flatnonzero(f0.pulse != f1.pulse)[0])
    assert t == f0.onset == f1.onset and not f0.pulse[:t].any()
    k = t-1
    base, means, commands = [], [], []
    for field in (f0, f1):
        z = field.state[:, k]
        y = field.state[:, k+np.asarray(H), 0]
        mask = np.isfinite(np.column_stack((z,y))).all(axis=1)
        base.append(z[mask])
        means.append((y[mask]-z[mask,:1]).mean(axis=0))
        commands.append(field.pulse[t:t+80])
    pool = np.concatenate(base)
    pred = [predict_all(pool, a, scale, models, dm) for a in commands]
    actual = means[0]-means[1]
    observed = (pred[0], pred[1])
    report = {}
    for m in observed[0]:
        v = (observed[0][m]-observed[1][m]).mean(0)
        archive[f"{key}_branch_{m}"] = v
        report[m] = dict(actual=actual.tolist(), predicted=v.tolist(), abs_error=abs(v-actual).tolist())
    archive[f"{key}_branch_actual"] = actual
    return dict(cells=list(map(len,base)), pulses=[int(a.sum()) for a in commands], models=report)


def run(root, history, output):
    output.mkdir(exist_ok=True, parents=True)
    files = sorted((root/"irregular").glob("min*_optmean_rep?.npz"))
    assert len(files) == 4
    lookup = {f.stem: panel(f) for f in files}
    cache = {n: (training_stats(z)[0], direct_stats(z)) for n,z in lookup.items()}
    report = {"h": H, "query": [4,9], "source_training": {n: training_stats(z)[1] for n,z in lookup.items()},
              "field_hashes": {f.name: hash_file(f) for f in files}}
    weights, bank = {}, {}
    loo = {}
    for test, field in lookup.items():
        scale, models, dm, w = fit_all([n for n in lookup if n != test], lookup, cache)
        loo[test] = dict(factual=factual(field,scale,models,dm,bank,test), branch=branch(field,scale,models,dm,bank,test))
        weights.update({test+"_"+k:v for k,v in w.items()})
    report["held_source_day"] = loo
    scale, models, dm, w = fit_all(list(lookup),lookup,cache)
    weights.update({"all_"+k:v for k,v in w.items()})
    beas = {}
    for iday, p in enumerate(sorted((root/"beas").glob("20??-??-??.npz"))):
        beas[p.stem] = {}
        for well, path in enumerate((p, p.parent/"rep2"/p.name)):
            report["field_hashes"][f"technical{well+1}/{path.name}"] = hash_file(path)
            key = f"beas_{iday}_{well}"
            f = panel(path)
            beas[p.stem][str(well+1)] = dict(factual=factual(f,scale,models,dm,bank,key),
                                           branch=branch(f,scale,models,dm,bank,key))
    report["external_days"] = beas
    original, complement = [history/n for n in ("panel.npz","complement-panel.npz")]
    report["field_hashes"].update({p.name:hash_file(p) for p in (original,complement)})
    report["paired_plans"] = {n: binary(panel(original,n+"_",onset=29), panel(complement,n+"_",onset=29),
                                       scale,models,dm,bank,n) for n in ("r4","r5")}
    np.savez_compressed(output/"weights.npz", **weights)
    np.savez_compressed(output/"predictions.npz", **bank)
    (output/"scores.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    run(*(Path(a) for a in sys.argv[1:]))
