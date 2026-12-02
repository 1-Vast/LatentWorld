"""Ten prespecified experiments on measured, noninfectious developmental RNA panels."""

import importlib.util
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import beta, spearmanr

from clock_head import Clock, calibrate, learn, prepare

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
PREV = RESEARCH / "2026-12-01-server-rollout"
sys.path.append(str(PREV / "dynamics"))
spec = importlib.util.spec_from_file_location("established_panel_protocol", PREV/"dynamics/run.py")
established = importlib.util.module_from_spec(spec)
spec.loader.exec_module(established)
split_panel = established.split_panel


def panel(name):
    if name == "JerberCells":
        path = HERE/"Jerber-cell-panel.npz"
        _, genes, days, means, _, _, fit, cal, test, groups = panel("Jerber")
        with np.load(path) as archive:
            raw = archive["draws"].astype(float)
            variance = archive["var"]
        state = np.concatenate([raw.mean(2), raw.var(2)], axis=-1)
        endpoint = np.concatenate([means, variance], axis=-1)
        return path, genes, days, raw, state, endpoint, fit, cal, test, groups
    if name == "CuomoCells":
        p = RESEARCH / "2026-12-01-predictive-state/panel.npz"
        z = np.load(p)
        eligible = z["labels"] == "train"
        expt = z["experiment"]
        groups = sorted(set(expt[eligible]), key=lambda k: sha256(k.encode()).digest())
        cal = eligible & np.isin(expt, groups[:3])
        fit, test = eligible & ~cal, z["labels"] == "test"
        genes = np.array(json.loads(p.with_suffix(".json").read_text())["features"])
        raw = z["draws"].astype(float)
        state = np.concatenate([raw.mean(2), raw.var(2)], axis=-1)
        endpoint = np.concatenate([z["means"], z["stds"] ** 2], axis=-1)
        return p, genes, [0, 1, 2], raw, state, endpoint, fit, cal, test, z["unit"]
    p = PREV / "inputs/cuomo.npz" if name == "Cuomo" else RESEARCH / "2026-12-01-partial-observation/intervals/jerber_means.npz"
    state, group, genes, _, fit, cal, test = split_panel(p, name)
    return p, genes, ([0, 1, 2, 3] if name == "Cuomo" else [11, 30, 52]), state, state, state, fit, cal, test, group


def macro(values, groups):
    return float(np.mean([np.mean(values[groups == group]) for group in np.unique(groups)]))


def corr(x, y):
    if min(np.ptp(x), np.ptp(y)) < 1e-12:
        return None
    return float(spearmanr(x.ravel(), y.ravel()).statistic)


def score_clock(pred, y, groups):
    m, v, a, b = pred
    lo, hi = beta.ppf(.1, a, b), beta.ppf(.9, a, b)
    err = np.abs(m-y)
    out = dict(mae=macro(err, groups), midpoint_mae=macro(np.abs(y-.5), groups),
               nll=macro(-beta.logpdf(y, a, b), groups), coverage80=macro((lo <= y) & (y <= hi), groups),
               width80=macro(hi-lo, groups), uncertainty_error_spearman=corr(v, err))
    out["groups"] = {str(g): dict(mae=float(err[groups == g].mean()),
                                 coverage80=float(((lo <= y) & (y <= hi))[groups == g].mean())) for g in np.unique(groups)}
    across = {}
    for g in np.unique(groups):
        mg = m[groups == g].reshape(np.sum(groups == g), m.shape[1], -1)
        pairs = []
        for i in range(m.shape[1]-1):
            for j in range(i+1, m.shape[1]):
                first, second = mg[:, i].ravel(), np.sort(mg[:, j].ravel())
                pairs.append(np.mean(1.-(.5*np.searchsorted(second, first, "left")+.5*np.searchsorted(second, first, "right"))/len(second)))
        across[str(g)] = float(np.mean(pairs))
    out["stage_concordance"] = float(np.mean(list(across.values())))
    return out


def solve(x, y, lam=1.):
    mx, my = x.mean(0), y.mean(0)
    centered = x-mx
    weight = centered.T @ np.linalg.solve(centered @ centered.T + lam * np.eye(len(x)), y-my)
    return lambda query: (query-mx) @ weight + my


def summary(model, x, cells):
    m, v, _, _ = model(x)
    if cells:
        return np.stack([m.mean(-1), v.mean(-1) + m.var(-1)], -1)
    return np.stack([m, v], -1)


def nearest(train, x, self_match=False):
    distances = cdist(x, train)
    if self_match:
        np.fill_diagonal(distances, np.inf)
    return distances.min(1)


def transition(source, target, feature, arm, seed):
    center, scale = source.mean(0), np.maximum(.05, source.std(0))
    ref = (source-center)/scale/np.sqrt(source.shape[-1])
    dist = nearest(ref, ref, True)
    threshold = np.quantile(dist, .9)
    tcenter, tscale = feature.mean(0), np.maximum(1e-5, feature.std(0))

    def matrix(x, t, training=False):
        rna = (x-center)/scale/np.sqrt(source.shape[-1])
        if arm == "rna":
            return rna
        time = (t-tcenter)/tscale/np.sqrt(t.shape[-1])
        if arm == "perm" and training:
            time = time[np.random.default_rng(seed).permutation(len(time))]
        if arm == "tau":
            return time
        if arm == "gate":
            distance = dist if training else nearest(ref, rna)
            time = time * (distance <= threshold)[:, None]
        return np.concatenate([rna, .25*time], axis=1)
    readout = solve(matrix(source, feature, True), target)
    return lambda x, t: readout(matrix(x, t))


def cal_labels(x, days):
    grid = np.linspace(.05, .95, len(days)).reshape(1, len(days), *([1]*(x.ndim-3)))
    return np.broadcast_to(grid, x.shape[:-1]).copy()


def run(name):
    path, genes, days, raw, state, endpoint, fit, cal, test, ids = panel(name)
    cells = raw.ndim == 4
    suffix = lambda x: x.reshape(-1, raw.shape[-1])
    labels = cal_labels(raw, days)
    x, y = suffix(raw[fit]), labels[fit].ravel()
    reference = prepare(x, genes)
    masks = np.random.default_rng(313).random(len(genes)) >= .25
    masks = np.broadcast_to(masks, raw[test].shape)
    a = dict(rows=np.flatnonzero(test), fit=np.flatnonzero(fit), calibration=np.flatnonzero(cal), groups=ids[test],
             labels=labels[test], days=days, actual=endpoint[test], source=state[test], raw=raw[test], mask=masks[0,0].reshape(-1,len(genes))[0])
    r = dict(panel=str(path.relative_to(RESEARCH)), input_sha256=sha256(path.read_bytes()).hexdigest(),
             histories=[int(g.sum()) for g in (fit, cal, test)], genes=len(genes), days=days, rounds={})
    for i in range(1, 6):
        model = learn(reference, x, y, i) if i < 5 else calibrate(model, suffix(raw[cal]), labels[cal].ravel())
        complete = model(raw[test])
        a[f"R{i}"] = np.stack(complete)
        r["rounds"][f"R{i}"] = score_clock(complete, labels[test], ids[test])
        if i >= 3:
            hidden = model(raw[test], masks)
            a[f"R{i}masked"] = np.stack(hidden)
            r["rounds"][f"R{i}"]["masked"] = score_clock(hidden, labels[test], ids[test])
            sentinel = np.where(masks, raw[test], 1.e20)
            np.testing.assert_equal(hidden, model(sentinel, masks))
    r["rounds"]["R5"]["precision_multiplier"] = float(model.w["multiplier"])
    time_data = summary(model, raw[fit], cells)
    slope, bias = np.polyfit(time_data[...,0].ravel(), np.tile(days, fit.sum()), 1)
    model.w.update(day_slope=slope, day_intercept=bias)
    model.save(HERE/f"{name}-head.npz")
    test_summary = summary(model, raw[test], cells)
    date = test_summary[...,0]*slope+bias
    a.update(day_prediction=date, test_time=test_summary)
    intervals = np.diff(days)
    delta_err = np.abs(np.diff(date,axis=1)-intervals)
    r["rounds"]["R6"] = dict(days_mae=macro(np.abs(date-days),ids[test]), constant_days_mae=float(np.abs(np.mean(days)-np.array(days)).mean()),
                            adjacent_interval_mae=macro(delta_err,ids[test]),constant_elapsed_mae=float(abs(intervals-intervals.mean()).mean()),
                            unique_requested_gap_from_same_first_stage=np.diff([days[0]]+days[1:]).cumsum().tolist())
    if cells:
        cm, cv = model(raw[test])[:2]
        a.update(within_variance=cv.mean(-1),between_variance=cm.var(-1),mean_rna_time=np.stack(model(raw[test].mean(-2))[:2],-1))
        r["rounds"]["R7"] = dict(mixture_mae=macro(np.abs(test_summary[...,0]-labels[test][...,0]),ids[test]),
                                mean_rna_mae=macro(np.abs(a["mean_rna_time"][...,0]-labels[test][...,0]),ids[test]),
                                within_beta_variance=macro(a["within_variance"],ids[test]),
                                between_cell_variance=macro(a["between_variance"],ids[test]))
    else:
        r["rounds"]["R7"] = {"representation":"群体均值 RNA 编码；细胞混合和方差另见 CuomoCells"}
    train, truth = state[fit], endpoint[fit]
    # Teacher states in the 16-cell experiment are noisy 16-draw summaries; all supervised
    # outcomes use the actual pooled moments of every measured cell in each future group.
    heads, adapters = {}, {}
    for start in range(len(days)-1):
        if cells:
            loc, scale = train[:,start].mean(0), np.maximum(.05, train[:,start].std(0))
            infer = solve((train[:,start]-loc)/scale/np.sqrt(len(loc)), time_data[:,start])
            adapters[start] = (loc, scale, infer)
        for finish in range(start+1,len(days)):
            heads[start, finish] = {arm: transition(train[:,start],truth[:,finish],time_data[:,start],arm,838+start)
                                   for arm in ("rna","plus","tau","perm","gate")}

    def rollout(x, time, start, finish, arm, recursive):
        for step in (range(start,finish) if recursive else [start]):
            if step != start:
                if cells:
                    loc, scale, infer = adapters[step]
                    time = infer((x-loc)/scale/np.sqrt(len(loc)))
                else:
                    time = summary(model, x, False)
            target_stage = step+1 if recursive else finish
            x = heads[step,target_stage][arm](x,time)
            if cells:
                x[:,len(genes):] = np.maximum(x[:,len(genes):],0.)
        return x

    for k in (8,9,10):
        r["rounds"][f"R{k}"] = {}
    for start in range(len(days)-1):
        for finish in range(start+1,len(days)):
            # Rebuild queries end-to-end with all later stages overwritten.
            shuffled_raw, shuffled_state = raw[test].copy(), state[test].copy()
            shuffled_raw[:,start+1:] = -1.e10
            shuffled_state[:,start+1:] = 1.e10
            for rec in ([False,True] if finish-start>1 else [False]):
                tag = f"{start}_{finish}_{'roll' if rec else 'direct'}"
                for arm in ("rna","plus","tau","perm","gate"):
                    estimate = rollout(state[test][:,start], test_summary[:,start],start,finish,arm,rec)
                    replay = rollout(shuffled_state[:,start], summary(model,shuffled_raw[:,start],cells),start,finish,arm,rec)
                    np.testing.assert_allclose(estimate,replay,rtol=0,atol=1e-11)
                    a[f"{tag}_{arm}"] = estimate
                    rr = "R10" if arm=="gate" else "R8" if finish==start+1 else "R9"
                    per = {}
                    for block, sub in ([("mean",slice(0,len(genes))),("variance",slice(len(genes),None))] if cells else [("mean",slice(None))]):
                        rmse = np.sqrt(np.square(estimate[:,sub]-endpoint[test][:,finish,sub]).mean(1))
                        per[block] = dict(macro=macro(rmse,ids[test]),by_group={str(g):float(rmse[ids[test]==g].mean()) for g in sorted(set(ids[test]))})
                    r["rounds"][rr].setdefault(tag,{})[arm]=per
    trained = model.encode(x)[:,1:]
    held = model.encode(suffix(raw[test]))[:,1:]
    radius = np.concatenate([cdist(row,trained).min(1) for row in np.array_split(held,max(1,len(held)//256))]).reshape(labels[test].shape)
    far = radius > model.w["threshold"]
    m,v = model(raw[test])[:2]
    a.update(distance=radius, far=far)
    r["rounds"]["R10"]["support"] = {str(key):dict(n=int((far==key).sum()),stage_mae=float(np.abs(m-labels[test])[far==key].mean()),beta_sd=float(np.sqrt(v)[far==key].mean())) if (far==key).any() else {"n":0} for key in (False,True)}
    lone = model(suffix(raw[test])[:1])[0]
    together = model(np.concatenate([suffix(raw[test])[-12:],suffix(raw[test])[:1]]))[0][-1]
    r["rounds"]["R10"]["batch_change_max_abs"] = float(np.max(np.abs(lone-together)))
    r["rounds"]["R10"]["future_overwrite_all_forecast_arms_pass"] = True
    np.savez_compressed(HERE/f"{name}-predictions.npz",**a)
    return r


if __name__ == "__main__":
    results = {name:run(name) for name in ("Cuomo","Jerber","CuomoCells","JerberCells")}
    (HERE/"scores.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
