"""Forecast BMP shutdown contrasts from a shared SMAD4 state in Teague Figure 4."""
import argparse
import csv
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear


DATES = ("220629", "220812")
TIME = np.arange(1., 42.125, .25)
CUT = np.flatnonzero(TIME == 20.)[0]
TAU = 12./np.log(2.)
MARKERS = ("terminal_SMAD4_over_baseline", "mean_cell_log1p_ISL1", "mean_cell_log1p_NANOG")
FIELD_RIDGE, READER_RIDGE = .0001, .05


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf8") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def balance(*levels):
    keys = [()] * len(levels[0])
    weight = np.ones(len(keys))
    for level in levels:
        children = defaultdict(set)
        for k,v in zip(keys, level):
            children[k].add(v)
        weight /= [len(children[k]) for k in keys]
        keys = [k+(v,) for k,v in zip(keys, level)]
    _, inv, count = np.unique(np.asarray([str(k) for k in keys]), return_inverse=True, return_counts=True)
    return weight/count[inv]


def read_panel(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    if manifest["cut_hours"] != 20:
        raise ValueError("Expected a 20-hour cut")
    c = [r for r in rows(folder/"conditions.tsv") if int(r["use_in_branch"])]
    date = np.array([r["date"] for r in c]); condition = np.array([int(r["condition"]) for r in c])
    dose = np.array([float(r["initial_ldn_nm"]) for r in c]); duration = np.array([float(r["bmp_duration_hours"]) for r in c])
    index = {(d,k):i for i,(d,k) in enumerate(zip(date,condition))}
    traces = [defaultdict(list) for r in c]
    for r in rows(folder/"signal.tsv.gz"):
        i = index.get((r["date"], int(r["condition"])))
        if i is not None and int(r["n"]) > 0:
            traces[i][float(r["hours"])].append(float(r["mean"]))
    clock, signal = [], []
    for a in traces:
        t = np.array(sorted(a))
        if not len(t) or t[0] > 1 or t[-1] < 40:
            raise ValueError(f"Insufficient signal support {t[:1]}, {t[-1:]}")
        clock.append(t); signal.append(np.array([np.mean(a[h]) for h in t]))
    # Use the same calibration rule on all dates. All eligible arms share the
    # protocol through hour 1. Balance dose, duration, and fields within date.
    masks = [lambda t:t < -1e-8, lambda t:np.abs(t) <= 1e-8, lambda t:(t >= -1e-8)&(t <= 1+1e-8)]
    mode = next(k for k,mask in enumerate(masks) if all(mask(t).any() for t in clock))
    baselines = np.empty(len(c))
    for d in np.unique(date):
        ids = np.flatnonzero(date == d)
        weight = balance(dose[ids], duration[ids])
        baseline = weight@np.array([v[masks[mode](t)].mean() for t,v in ((clock[i],signal[i]) for i in ids)])
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError(f"Invalid shared baseline for {d}")
        baselines[ids] = baseline
    signal = [v/b for v,b in zip(signal, baselines)]
    fields = defaultdict(lambda: [np.zeros(2),np.zeros(2, int)])
    clipped = np.zeros((len(c),2), int)
    for r in rows(folder/"endpoint_cells.tsv.gz"):
        i = index.get((r["date"],int(r["condition"])))
        if i is None:
            continue
        values = np.array([float(r["isl1"]),float(r["nanog"])])
        good = np.isfinite(values)
        clipped[i] += good & (values <= 0)
        sums, count = fields[i, int(r["if_field"])]
        sums[good] += np.log1p(np.maximum(values[good], 0.))
        count[good] += 1
    truth = np.full((len(c),3),np.nan)
    terminal_hour = np.array([t[np.argmin(abs(t-42))] for t in clock])
    for i,(t,v) in enumerate(zip(clock,signal)):
        truth[i,0] = v[np.argmin(abs(t-42))]
        means = [np.divide(s,n,out=np.full(2,np.nan),where=n>0) for (j,_),(s,n) in fields.items() if j==i]
        if means:
            truth[i,1:] = np.nanmean(means, axis=0)
    if not np.isfinite(truth).all():
        raise ValueError("A declared eligible arm is missing a terminal readout")
    return date, condition, dose, duration, clock, signal, truth, baselines, mode, clipped, terminal_hour


def pool_history(t, y, ids, grid, boundary, strict):
    # Clamp only to samples available at the requested information boundary.
    curves = []
    for i in ids:
        ok = t[i] < boundary-1e-8 if strict else t[i] <= boundary+1e-8
        if not ok.any():
            raise ValueError("No lawful prefix sample")
        curves.append(np.interp(grid, t[i][ok], y[i][ok]))
    curves = np.stack(curves)
    return curves.mean(axis=0), curves


def memory(signal, grid):
    area, leak = 0., 0.
    for dt,a,b in zip(np.diff(grid),signal[:-1],signal[1:]):
        value = (a+b)/2
        area += dt*value
        decay = np.exp(-dt/TAU)
        leak = decay*leak + TAU*(1-decay)*value
    return np.array([signal[-1],area,leak])


def features(s, t, dose, stop):
    s,t,dose,stop = np.broadcast_arrays(s,t,dose,stop)
    on = t < stop
    off = ~on
    d = np.log1p(dose)/np.log(1001.)
    fast, slow = np.exp(-t/2.), np.exp(-t/8.)
    age = np.maximum(t-stop,0.)
    return np.stack((-s*on,-s*off,on,on*d,on*d*d,on*fast,on*slow,on*d*fast,on*d*slow,
                     off,off*np.exp(-age/2.),off*np.exp(-age/8.)),axis=-1)


def fit_field(clock, signal, dose, duration, ids, weights):
    xs, ys, ws = [],[],[]
    for i,w in zip(ids, weights):
        t, s = clock[i], signal[i]
        h = np.diff(t)
        keep = (t[:-1]>=0)&(t[1:]<=42+1e-8)&~((t[:-1]<duration[i]-1e-8)&(t[1:]>duration[i]+1e-8))
        if not keep.any():
            raise ValueError("No training signal edges")
        # A three-node time integral of the affine field on the observed straight bridge.
        pts, quadrature = np.polynomial.legendre.leggauss(3)
        x = sum(q/2*features(s[:-1]+(u+1)/2*np.diff(s), t[:-1]+(u+1)/2*h, dose[i], duration[i])
                for u,q in zip(pts, quadrature))
        xs.append(x[keep]); ys.append((np.diff(s)/h)[keep]); ws.append(w*h[keep]/h[keep].sum())
    x,y,w = np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    root = np.sqrt(w)
    xx = np.vstack((root[:,None]*x, np.sqrt(FIELD_RIDGE)*np.eye(x.shape[1])))
    yy = np.r_[root*y, np.zeros(x.shape[1])]
    lo = np.full(x.shape[1],-np.inf); hi = np.full(x.shape[1],np.inf)
    lo[:2] = 1/48; hi[:2] = 2.
    result = lsq_linear(xx,yy,bounds=(lo,hi),tol=1e-12)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def walk(z, times, dose, stop, coef):
    path = [np.asarray(z, float).copy()]
    for t,u in zip(times[:-1],times[1:]):
        dt = u-t
        s,area,leak = path[-1]
        midpoint = s+dt/2*(features(s,t,dose,stop)@coef)
        new = s+dt*(features(midpoint,t+dt/2,dose,stop)@coef)
        level = (s+new)/2
        decay = np.exp(-dt/TAU)
        path.append(np.array([new, area+dt*level, leak*decay+TAU*(1-decay)*level]))
    return np.stack(path)


def fit_read(x, y, dates, w):
    # Train-date nuisance intercepts cancel staining offsets in supervised slopes.
    # The pooled training offset is used on held dates, including for absolute scores.
    x0, y0 = x.copy(), y.copy()
    for d in np.unique(dates):
        p = dates == d
        q = w[p]/w[p].sum()
        x0[p] -= q@x[p]; y0[p] -= q@y[p]
    sd = np.sqrt(w@(x0**2))
    sd[sd<1e-8] = 1.
    a = x0/sd
    coef = np.linalg.solve(a.T@(w[:,None]*a)+READER_RIDGE*np.eye(a.shape[1]),a.T@(w[:,None]*y0))/sd[:,None]
    return coef, w@y - (w@x)@coef


def scalar_read(x, thresholds):
    return np.column_stack((x,np.maximum(0.,x[:,None]-thresholds)))


def direct_x(dose, duration, initial):
    d, h = np.log1p(dose)/np.log(1001.), duration/42.
    shape = np.column_stack((d,d*d,h,h*h,d*h,d*h*h,d*d*h))
    return np.column_stack((shape,initial,initial*h[:,None],initial*d[:,None]))


def cut_jacobian(stops, coef):
    """Jacobian of the discrete terminal (signal, area, leaky area) in the hour-20 state."""
    z = np.broadcast_to(np.eye(3), (len(stops),3,3)).copy()
    for t,u in zip(TIME[CUT:-1], TIME[CUT+1:]):
        dt = u-t
        k = np.where(t < stops, coef[0], coef[1])
        factor = 1-dt*k+.5*(dt*k)**2
        end = z[:,0]*factor[:,None]
        level = (end+z[:,0])/2
        z[:,0] = end
        z[:,1] += dt*level
        decay = np.exp(-dt/TAU)
        z[:,2] = decay*z[:,2]+TAU*(1-decay)*level
    return z


def pairs(ids, doses, durations):
    return [(a,b) for d in np.unique(doses[ids])
            for a,b in itertools.combinations(sorted(ids[doses[ids]==d],key=lambda k:durations[k]),2)]


def score(pred, truth, groups):
    err = pred-truth
    by = {str(float(d)):np.mean(err[groups==d]**2,axis=0).tolist() for d in np.unique(groups)}
    return {"dose_macro_rmse":np.sqrt(np.mean(list(by.values()),axis=0)).tolist(), "mse_by_dose":by, "pairs":len(err)}


def main(args):
    date, cond, dose, dur, clocks, sig, truth, base, mode, clipped, end_hour = read_panel(args.panel)
    initial, measured_mid = np.zeros((len(date),3)), np.zeros((len(date),3))
    prefix_rms = np.zeros(len(date))
    prefix_grid = np.arange(0.,20.125,.25)
    for d in np.unique(date):
        for v in np.unique(dose[date==d]):
            ids = np.flatnonzero((date==d)&(dose==v))
            g = prefix_grid[prefix_grid<=1.]
            init,_ = pool_history(clocks,sig,ids,g,1.,False)
            hist,arms = pool_history(clocks,sig,ids,prefix_grid,20.,True)
            initial[ids] = memory(init,g)
            measured_mid[ids] = memory(hist,prefix_grid)
            prefix_rms[ids] = np.sqrt(np.mean((arms-hist)**2,axis=1))
    paths_list, field_weights, summ = [], {}, {}
    target_ids = []
    contrasts = defaultdict(list)
    common, common_scaled, pair_kind, dose_support = [], [], [], []
    endpoint_models = ("current","integral","leaky","observed_current","observed_integral","observed_leaky",
                       "swap_integral","swap_leaky","prior_integral","direct","observed_direct")
    for fold,held in enumerate(DATES):
        tr,te = np.flatnonzero(date!=held),np.flatnonzero(date==held)
        w = balance(date[tr],dose[tr],dur[tr])
        coef = fit_field(clocks,sig,dose,dur,tr,w)
        saved = {"field":coef, "train_rows":tr, "test_rows":te, "condition_weights":w}
        full = np.empty((len(date),len(TIME),3))
        measured = np.empty_like(full); swapped = np.empty_like(full); prior = np.empty_like(full)
        swap_dose = np.empty(len(date))
        for d in np.unique(date):
            doses = np.unique(dose[date==d])
            mids = {}
            for v in doses:
                a = np.flatnonzero((date==d)&(dose==v))[0]
                mids[v] = walk(initial[a],TIME[:CUT+1],v,42.,coef)
            for k,v in enumerate(doses):
                ids = np.flatnonzero((date==d)&(dose==v))
                pre = mids[v]
                other = doses[(k+1)%len(doses)]
                # Only the foreign memory changes at the cut. Keep the recipient's current signal.
                wrong = pre[-1].copy(); wrong[1:] = mids[other][-1,1:]
                available = np.unique(dose[tr])
                closest = available[np.argmin(np.abs(np.log1p(available)-np.log1p(v)))]
                candidates = tr[dose[tr]==closest]
                init_prior = balance(date[candidates],dur[candidates])@initial[candidates]
                pre_prior = walk(init_prior,TIME[:CUT+1],v,42.,coef)
                for i in ids:
                    swap_dose[i] = other
                    for arr,head,z in ((full,pre,pre[-1]),(measured,pre,measured_mid[i]),
                                       (swapped,pre,wrong),(prior,pre_prior,pre_prior[-1])):
                        arr[i,:CUT] = head[:-1]
                        arr[i,CUT:] = walk(z,TIME[CUT:],v,dur[i],coef)
                    np.testing.assert_array_equal(full[i,:CUT+1],pre)
                # Every proposed schedule with this prefix has a byte-identical open state at 20 h.
                np.testing.assert_array_equal(full[ids,CUT],np.broadcast_to(pre[-1],(len(ids),3)))
        ys = {"direct":np.zeros_like(truth)}
        xd = direct_x(dose,dur,initial)
        h = dur[:,None]/42.
        d = np.log1p(dose[:,None])/np.log(1001.)
        measured_x = np.column_stack((xd,measured_mid,measured_mid*h,measured_mid*d))
        for key,design in (("direct",xd),("observed_direct",measured_x)):
            beta,bias = fit_read(design[tr],truth[tr],date[tr],w)
            ys[key] = design@beta+bias
            saved[key+"_beta"], saved[key+"_bias"] = beta,bias
        jac = cut_jacobian(dur[te],coef)
        diagnostics = {}
        for k,key in enumerate(("current","integral","leaky")):
            x = full[:,-1,k]
            sorter = np.argsort(x[tr],kind="stable")
            cut = np.interp([.25,.5,.75],np.cumsum(w[sorter]),x[tr][sorter])
            beta,bias = fit_read(scalar_read(x[tr],cut),truth[tr,1:],date[tr],w)
            saved.update({key+"_knots":cut,key+"_beta":beta,key+"_bias":bias})
            # Right derivatives of the piecewise-linear endpoint reader.
            derivative = beta[0]+(x[te,None]>=cut)@beta[1:]
            gradient = np.empty((len(te),3,3))
            gradient[:,0,:] = jac[:,0,:]
            gradient[:,1:,:] = derivative[:,:,None]*jac[:,None,k,:]
            diagnostics[key+"_endpoint_cut_jacobian"] = gradient
            for name,path in ((key,full),("observed_"+key,measured),("swap_"+key,swapped),("prior_"+key,prior)):
                if name in endpoint_models:
                    ys[name] = np.column_stack((path[:,-1,0],scalar_read(path[:,-1,k],cut)@beta+bias))
        target_ids.extend(te.tolist())
        fold_out = {key+"_endpoints":ys[key][te] for key in endpoint_models}
        fold_out.update(diagnostics)
        fold_out.update(open_path=full[te],observed_path=measured[te],swap_path=swapped[te],prior_path=prior[te],
                        swap_source_dose=swap_dose[te],mid_z=full[te,CUT],observed_mid_z=measured_mid[te])
        paths_list.append(fold_out)
        field_weights.update({f"f{fold}_"+key:value for key,value in saved.items()})
        train_pairs = pairs(tr[date[tr]!="220609"],dose,dur)
        if not train_pairs:
            raise ValueError("No observed training contrasts")
        ta,tb = np.asarray(train_pairs).T
        ss = defaultdict(list)
        for a,b in pairs(te,dose,dur):
            same = dose[ta]==dose[a]
            closest = np.abs(np.log1p(dose[ta])-np.log1p(dose[a]))
            eligible = same if same.any() else np.isclose(closest,closest.min())
            distance = abs(dur[ta]-dur[a])+abs(dur[tb]-dur[b])
            donors = eligible & np.isclose(distance,np.min(distance[eligible]))
            delta = truth[tb[donors]]-truth[ta[donors]]
            common.append(delta.mean(axis=0))
            common_scaled.append(np.mean(delta*((dur[b]-dur[a])/(dur[tb[donors]]-dur[ta[donors]]))[:,None],axis=0))
            kind = ("exact" if same.any() and np.min(distance[same])<1e-8 else
                    "nearest32_to_42" if (same.any() and dur[a] in (32.,32.5) and dur[b]==42 and
                                          ((dur[ta[same]]>=32)&(dur[ta[same]]<=32.5)&(dur[tb[same]]==42)).any()) else
                    "outside_training_pair_grid")
            pair_kind.append(kind); dose_support.append(bool(same.any()))
            contrasts["early"].append(a); contrasts["late"].append(b)
            ss["all"].append(len(common)-1)
            ss[kind].append(len(common)-1)
        summ[held] = {key:indices for key,indices in ss.items()}
    ids = np.array(target_ids)
    reverse = {v:i for i,v in enumerate(target_ids)}
    out = {key:np.concatenate([f[key] for f in paths_list],axis=0) for key in paths_list[0]}
    a,b = (np.array([reverse[v] for v in contrasts[key]]) for key in ("early","late"))
    out.update(date=date[ids],condition=cond[ids],dose=dose[ids],duration=dur[ids],time=TIME,truth=truth[ids],
               initial_signal=initial[ids,0],initial_state=initial[ids],baseline=base[ids],observed_terminal_hour=end_hour[ids],
               prefix_arm_rms=prefix_rms[ids],nonpositive_if_cells=clipped[ids],pair_early=a,pair_late=b,
               pair_kind=np.array(pair_kind),pair_same_training_dose=np.array(dose_support),markers=np.array(MARKERS),
               common_delta=np.array(common),common_scaled_delta=np.array(common_scaled),zero_delta=np.zeros((len(a),3)))
    out["truth_delta"] = out["truth"][b]-out["truth"][a]
    out["pair_lead_from_cut_hours"] = out["duration"][a]-TIME[CUT]
    out["pair_lead_from_origin_hours"] = out["duration"][a]-TIME[0]
    for early,late in zip(a,b):
        shared = TIME<=out["duration"][early]
        np.testing.assert_array_equal(out["open_path"][early,shared],out["open_path"][late,shared])
    for key in ("current","integral","leaky"):
        jac = out[key+"_endpoint_cut_jacobian"]
        out[key+"_delta_cut_jacobian"] = jac[b]-jac[a]
    for name in endpoint_models:
        q = out[name+"_endpoints"]
        out[name+"_delta"] = q[b]-q[a]
    out["measured_signal_grid"] = np.stack([np.interp(TIME,clocks[i],sig[i],left=np.nan,right=np.nan) for i in ids])
    absolute = {}
    for date_key, groups in summ.items():
        loc = np.flatnonzero(out["date"]==date_key)
        weights = balance(out["dose"][loc],out["duration"][loc])
        absolute[date_key] = {m:np.sqrt(weights@((out[m+"_endpoints"][loc]-out["truth"][loc])**2)).tolist()
                              for m in endpoint_models}
        for key, indices in list(groups.items()):
            rr = np.array(indices)
            groups[key] = {m:score(out[m+"_delta"][rr],out["truth_delta"][rr],out["dose"][a[rr]])
                           for m in (*endpoint_models,"common","common_scaled","zero")}
    report=dict(markers=MARKERS, dates=summ, absolute_endpoint_rmse=absolute,
                cut_hours=20, integration_step_hours=.25, leak_half_life_hours=12.,
                baseline_rule=("t<0","t=0","0<=t<=1")[mode], memory="Integral of normalized signal from 0 h.",
                temporal_input="All eligible arms of one date/dose share a 0-1 h origin. Measured updates use only frames strictly before 20 h.",
                swapped="Exchange only both integrated coordinates between doses within a date; keep the recipient signal and schedule.",
                fitting="Two whole branching-date folds; 220609 continuous reference in both. Training-date nuisance intercepts removed in readers.",
                unit="Separate field-averaged SMAD and IF populations. Same-dose later shutdown minus earlier shutdown; pairs within dose, then doses equal.",
                endpoint_transform="Within field mean cell log1p(max(raw intensity,0)), then equal IF fields. No held-date marker normalization.",
                exact_pairs=int((np.array(pair_kind)=="exact").sum()),nearest32_pairs=int((np.array(pair_kind)=="nearest32_to_42").sum()),
                source_manifest=json.loads((args.panel/"manifest.json").read_text()))
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"predictions.npz",**out)
    np.savez_compressed(args.out/"weights.npz",date=date,condition=cond,dose=dose,duration=dur,**field_weights)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
