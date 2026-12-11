"""An empirical sustained-dose template and a shared shutdown time constant for Figure 4."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import signal_flow as flow


GRID = np.arange(0., 42.125, .25)
EARLY = GRID <= 1.
METHODS = ("template_prior", "template_early")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_rate(clocks, signal, date, dose, stop, train):
    shut = train[stop[train]<42]
    cw = flow.balance(date[shut], dose[shut], stop[shut])
    blocks = []
    for i,weight in zip(shut,cw):
        t,y = clocks[i],signal[i]
        old = np.flatnonzero(t <= stop[i]+1e-8)
        obs = (t>stop[i]+1e-8)&(t<=42+1e-8)
        age = t[obs]-stop[i]
        if not len(old) or not len(age):
            raise ValueError("No observed shutdown interval")
        widths = np.diff(np.r_[0.,age])
        blocks.append(np.column_stack((age, y[obs]-1., np.full(len(age),y[old[-1]]-1.),
                                       weight*widths/widths.sum())))
    age, target, initial, w = np.concatenate(blocks).T
    def loss(k):
        return float(w@((initial*np.exp(-k*age)-target)**2))
    grid = np.geomspace(1/48,2.,257)
    profile = np.array([loss(k) for k in grid])
    best = int(np.argmin(profile))
    bounds = (grid[max(0,best-1)],grid[min(len(grid)-1,best+1)])
    refined = minimize_scalar(loss,bounds=bounds,method="bounded",options={"xatol":1e-11})
    rate = min((grid[best],refined.x),key=loss)
    if loss(rate)>profile.min()+1e-12:
        raise ValueError("Shutdown rate fails the independent grid bound")
    return rate, dict(shutdown_rows=shut, rate=np.array(rate), rate_grid=grid,
                      rate_grid_training_mse=profile, rate_training_mse=np.array(loss(rate)))


def forecast(curve, stop, rate, early):
    on = curve.copy()
    if early is not None:
        if on[EARLY][-1]<=0:
            raise ValueError("Cannot calibrate the sustained template's 1-h signal")
        on *= early[-1]/on[EARLY][-1]
        on[EARLY] = early
    s = on.copy()
    after = GRID > stop
    if after.any():
        s[after] = 1+(np.interp(stop,GRID,on)-1)*np.exp(-rate*(GRID[after]-stop))
    area = np.r_[0.,np.cumsum(np.diff(GRID)*(s[1:]+s[:-1])/2)]
    return np.column_stack((s,area))


def main(args):
    data = flow.read_panel(args.panel)
    date, cond, dose, stop, clocks, signal, truth = data[:7]
    with np.load(args.signal/"predictions.npz",allow_pickle=False) as f:
        out = {k:f[k] for k in ("date","condition","dose","duration","time","truth","truth_delta","pair_early",
                                 "pair_late","pair_kind","pair_same_training_dose","markers","measured_signal_grid")}
        for arm in ("integral","prior_integral","direct"):
            out[arm+"_endpoints"] = f[arm+"_endpoints"]
            out[arm+"_delta"] = f[arm+"_delta"]
        out["integral_signal"] = f["open_path"][:,:,0]
        out["prior_integral_signal"] = f["prior_path"][:,:,0]
    q = np.concatenate([np.flatnonzero(date==d) for d in flow.DATES])
    for k,a in (("date",date),("condition",cond),("dose",dose),("duration",stop)):
        np.testing.assert_array_equal(out[k],a[q])
    np.testing.assert_allclose(truth[q],out["truth"],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(out["time"],GRID[~(GRID<1.)])
    early = np.empty((len(date),int(EARLY.sum())))
    for day in np.unique(date):
        for d in np.unique(dose[date==day]):
            ids = np.flatnonzero((date==day)&(dose==d))
            early[ids] = flow.pool_history(clocks,signal,ids,GRID[EARLY],1.,False)[0]
    save = dict(date=date,condition=cond,dose=dose,duration=stop,time=GRID)
    audit = {}
    for arm in METHODS:
        out[arm+"_path"] = np.empty((len(q),len(GRID),2))
        out[arm+"_endpoints"] = np.empty_like(out["truth"])
        out[arm+"_frozen_reader_endpoints"] = np.empty_like(out["truth"])
    for fold,held in enumerate(flow.DATES):
        train,test = np.flatnonzero(date!=held),np.flatnonzero(date==held)
        loc = np.flatnonzero(out["date"]==held)
        rate, params = fit_rate(clocks,signal,date,dose,stop,train)
        D = np.unique(dose[train])
        templates = np.empty((len(D),len(GRID)))
        refs = np.zeros((len(D),len(date)))
        for j,d in enumerate(D):
            use = train[(dose[train]==d)&(stop[train]==42)]
            if not len(use):
                raise ValueError(f"No sustained training curve for dose {d}")
            refs[j,use] = flow.balance(date[use],cond[use])
            templates[j] = refs[j,use]@np.stack([np.interp(GRID,clocks[i],signal[i]) for i in use])
        if not np.isin(dose[test],D).all() or refs[:,test].any():
            raise ValueError("Unmatched held dose or illegal sustained reference")
        w = flow.balance(date[train],dose[train],stop[train])
        params.update(doses=D,templates=templates,template_row_weights=refs,train_rows=train,test_rows=test,readout_weights=w)
        with np.load(args.signal/"weights.npz",allow_pickle=False) as original:
            np.testing.assert_array_equal(train,original[f"f{fold}_train_rows"])
            np.testing.assert_allclose(w,original[f"f{fold}_condition_weights"],rtol=0,atol=0)
            shared_knots,shared_beta,shared_bias = [original[f"f{fold}_integral_"+key] for key in ("knots","beta","bias")]
        params.update(frozen_reader_knots=shared_knots,frozen_reader_beta=shared_beta,frozen_reader_bias=shared_bias)
        checks = {}
        for arm in METHODS:
            paths = np.stack([forecast(templates[np.searchsorted(D,d)],h,rate,
                                       early[i] if arm=="template_early" else None) for i,(d,h) in enumerate(zip(dose,stop))])
            integral = paths[:,-1,1]
            order = np.argsort(integral[train],kind="stable")
            knots = np.interp([.25,.5,.75],np.cumsum(w[order]),integral[train][order])
            x = flow.scalar_read(integral,knots)
            beta,bias = flow.fit_read(x[train],truth[train,1:],date[train],w)
            endpoints = np.column_stack((paths[test,-1,0],x[test]@beta+bias))
            params.update({arm+"_knots":knots,arm+"_beta":beta,arm+"_bias":bias})
            out[arm+"_endpoints"][loc] = endpoints
            out[arm+"_path"][loc] = paths[test]
            same_reader = flow.scalar_read(integral[test],shared_knots)@shared_beta+shared_bias
            out[arm+"_frozen_reader_endpoints"][loc] = np.column_stack((paths[test,-1,0],same_reader))
            # Independently integrate stored levels by node quadrature weights and
            # evaluate the segmented reader by summing its interval slopes.
            trap = np.full(len(GRID),.25); trap[[0,-1]] /= 2
            area = paths[test,:,0]@trap
            np.testing.assert_allclose(area,integral[test],rtol=1e-12,atol=1e-12)
            # A geometric series gives the integral of the sampled exponential
            # tail without using any forecast value after the planned switch.
            geometric = []
            for i in test:
                j = np.flatnonzero(GRID==stop[i]).item()
                nstep = len(GRID)-1-j
                s = paths[i,:j+1,0]
                before = .25*(s.sum()-(s[0]+s[-1])/2)
                geom_sum = np.expm1(-.25*rate*nstep)/np.expm1(-.25*rate)
                after = .25*nstep + .125*(s[-1]-1)*(1+np.exp(-.25*rate))*geom_sum
                geometric.append(before+after)
            np.testing.assert_allclose(geometric,area,rtol=1e-12,atol=1e-12)
            values = np.broadcast_to(bias,(len(test),2)).copy()+area[:,None]*beta[0]
            for k,b in zip(knots,beta[1:]):
                values += np.maximum(0.,area-k)[:,None]*b
            np.testing.assert_allclose(values,endpoints[:,1:],rtol=1e-10,atol=1e-10)
            checks[arm] = dict(max_area_error=float(np.max(abs(area-integral[test]))),
                               max_geometric_area_error=float(np.max(abs(area-geometric))),
                               max_marker_error=float(np.max(abs(values-endpoints[:,1:]))))
        save.update({f"f{fold}_"+k:v for k,v in params.items()})
        audit[held] = dict(shared_shutdown_rate_per_hour=float(rate),half_life_hours=float(np.log(2)/rate),
                           sustained_reference_dates={str(d):date[refs[j]>0].tolist() for j,d in enumerate(D)},checks=checks)
    a,b = out["pair_early"],out["pair_late"]
    for arm in METHODS:
        E = out[arm+"_endpoints"]
        out[arm+"_delta"] = E[b]-E[a]
        locked = out[arm+"_frozen_reader_endpoints"]
        out[arm+"_frozen_reader_delta"] = locked[b]-locked[a]
        for left,right in zip(a,b):
            keep = GRID<=out["duration"][left]
            np.testing.assert_array_equal(out[arm+"_path"][left,keep],out[arm+"_path"][right,keep])
        out[arm+"_signal"] = out[arm+"_path"][:,GRID>=1,0]
    scores = {}
    for day in flow.DATES:
        scores[day] = {}
        ids = np.flatnonzero(out["date"][a]==day)
        for label in ("all",*np.unique(out["pair_kind"][ids])):
            use = ids if label=="all" else ids[out["pair_kind"][ids]==label]
            groups = out["dose"][a[use]]
            result = {}
            for arm in (*METHODS,"prior_integral","integral","direct"):
                result[arm] = flow.score(out[arm+"_delta"][use],out["truth_delta"][use],groups)
                if arm in METHODS:
                    locked = arm+"_frozen_reader"
                    result[locked] = flow.score(out[locked+"_delta"][use],out["truth_delta"][use],groups)
                if arm=="direct":
                    continue
                path = out[arm+"_signal"]-out["measured_signal_grid"]
                error = (path[b[use]]-path[a[use]])**2
                valid = (out["time"][None,:]>=out["duration"][a[use],None])&np.isfinite(error)
                if not valid.any(axis=1).all():
                    raise ValueError("No measured shared tail for a paired branch contrast")
                each = np.where(valid,error,0).sum(axis=1)/valid.sum(axis=1)
                result[arm]["post_divergence_signal_rmse"] = float(np.sqrt(np.mean(
                    [each[groups==d].mean() for d in np.unique(groups)])))
            scores[day][str(label)] = result
    matched = {"template_prior":"prior_integral","template_early":"integral"}
    macro = {}
    for arm,field in matched.items():
        def rmse(key):
            return np.sqrt(np.mean([np.square(scores[d]["all"][key]["dose_macro_rmse"]) for d in flow.DATES],axis=0))
        temp,shared,locked = rmse(arm),rmse(field),rmse(arm+"_frozen_reader")
        macro[arm] = dict(template=temp.tolist(),field=shared.tolist(),field_minus_template=(shared-temp).tolist(),
                          template_with_field_reader=locked.tolist(),fixed_reader_field_minus_template=(shared-locked).tolist())
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"predictions.npz",**out,template_time=GRID)
    np.savez_compressed(args.out/"weights.npz",**save)
    report = dict(markers=out["markers"].tolist(),controls=matched,paired_dates=scores,matched_date_macro=macro,rate_and_replay=audit,
                  signal_predictions_sha256=sha(args.signal/"predictions.npz"),signal_weights_sha256=sha(args.signal/"weights.npz"),
                  panel_manifest_sha256=sha(args.panel/"manifest.json"),scope="Post-hoc strong comparator on the same two branching dates.")
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("panel","signal","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    main(p.parse_args())
