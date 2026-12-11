"""Test if an observable, phase-consistent slope-to-height flux earns a place in the cut."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm, logm

from erk_probe import CUT, OUTCOME, START, encode, raw_panel


HEIGHT = np.arange(8)//2
SLOPE = np.arange(8)%2
HEIGHT_READOUT = np.eye(4)[HEIGHT]


def flux(reverse=False):
    direction = 2*SLOPE-1
    level = np.clip(HEIGHT + (-direction if reverse else direction), 0, 3)
    out = np.zeros((8,8))
    out[np.arange(8), 2*level+SLOPE] = 1
    return out-np.eye(8)


def select(base, increment, train, groups):
    # Pre-cut endpoints only, score against persistence in every source phase/date.
    ends = train[:, START+1:CUT+1] @ HEIGHT_READOUT
    starts = train[:, START:CUT]
    persistence = ((starts @ HEIGHT_READOUT-ends)**2).mean(-1)
    best = (-np.inf, 0.)
    grid = np.linspace(0, 1, 101)
    for rate in grid:
        proposal = starts@expm(base+rate*increment)@HEIGHT_READOUT
        gains = persistence-((proposal-ends)**2).mean(-1)
        value = min(float(gains[groups == day,t].mean())
                    for day in np.unique(groups) for t in range(gains.shape[1]))
        if value > best[0]+1e-12:
            best = (value,rate)
    return best[1], float(best[0])


def metrics(cut,kernels,actual,observed):
    y = np.stack([[cut@np.linalg.matrix_power(k,t) for t in (1,2,3,4)] for k in kernels])
    observed_score = (cut-observed)@HEIGHT_READOUT
    error = ((y[1]-y[0])-(actual[1]-actual[0]))@OUTCOME
    return y, dict(cut_mse=(observed_score**2).mean(),
                   early_mse=(error[:2]**2).mean(), late_mse=(error[2:]**2).mean())


def run(sources,old,out):
    out.mkdir(exist_ok=True,parents=True)
    source,other = [raw_panel(sources/f"dose{x}.npz") for x in (10,1)]
    rows=[]
    for day in ("1","2","3"):
        train = [r for r in source if r["day"] != day]
        b = np.quantile(np.concatenate([r["level"][:,CUT][np.isfinite(r["slope"][:,CUT])]
                                        for r in train]),[.25,.5,.75])
        s = np.nanmedian(np.concatenate([r["slope"][:,CUT] for r in train]))
        h = np.stack([encode(r,b,s)[1] for r in train])
        groups = np.array([r["day"] for r in train])
        with np.load(old/f"erk_{day}_10_open_K3.npz") as a:
            kernels = a["kernels"]
        recovered = logm(kernels[0])
        assert np.isrealobj(recovered)
        qp = recovered.copy()
        qp[HEIGHT[:,None]!=HEIGHT[None,:]] = 0
        # Suppress only numerical noise from repeated logarithm/exponential operations.
        qp -= np.diag(qp.diagonal())
        qp = np.maximum(qp,0)
        qp -= np.diag(qp.sum(1))
        qh = recovered - qp
        qh -= np.diag(qh.diagonal())
        qh = np.maximum(qh,0)
        qh -= np.diag(qh.sum(1))
        np.testing.assert_allclose(expm(qp+qh),kernels[0],atol=1e-11)
        calibration = {"rate_clock":qh,"write_slope":flux(),"reverse_slope":flux(True)}
        fitted = {name:select(qp,q,h,groups) for name,q in calibration.items()}
        for dose,data in ((10,source),(1,other)):
            test = [r for r in data if r["day"] == day]
            arms = np.stack([np.mean([encode(r,b,s)[1] for r in test if r["action"]==a],axis=0)
                             for a in (0,1)])
            visible,cut = arms[:,START].mean(0),arms[:,CUT].mean(0)
            actual=arms[:,CUT+1:]
            arrays=dict(actual=actual,origin=visible,observed_cut=cut,original_kernels=kernels)
            setups = [("reference","shared",visible@kernels[0]@kernels[0],kernels,np.nan,np.nan),
                      ("skip","reference_kernel",visible,kernels,0.,0.),
                      ("measured","reference_kernel",cut,kernels,np.nan,np.nan)]
            for name,q in calibration.items():
                rate,gain = fitted[name]
                k=expm(qp+rate*q)
                corrected = visible@k@k
                new = np.stack([k,kernels[1]])
                setups.extend([(name,"forecast_only",corrected,kernels,rate,gain),
                               (name,"shared",corrected,new,rate,gain)])
                if "slope" in name:
                    swapped=visible.reshape(4,2)[:,::-1].ravel()
                    setups.append((name+"_swap","forecast_only",swapped@k@k,kernels,rate,gain))
                    joint=visible.reshape(4,2)
                    product=np.outer(joint.sum(1),joint.sum(0)).ravel()
                    setups.append((name+"_independence","forecast_only",product@k@k,kernels,rate,gain))
            for name,context,z,k,rate,gain in setups:
                pred,vals = metrics(z,k,actual,cut)
                key=name+"_"+context
                arrays[key+"_cut"]=z
                arrays[key+"_prediction"]=pred
                arrays[key+"_kernels"]=k
                rows.append(dict(day=day,dose=dose,method=name,context=context,rate=rate,
                                 worst_training_gain=gain,**vals))
            np.savez_compressed(out/f"gate_{day}_{dose}.npz",**arrays)
    with (out/"GATE_RESULTS.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("source","reference","output"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    run(a.source,a.reference,a.output)
