"""Compare demographic and shared-well variance propagation on held-out reversals."""
import json
import os
import sys
from itertools import combinations
from pathlib import Path
import numpy as np

SOURCE = Path(os.environ["EMOND_ROOT"])
sys.path.insert(0, str(SOURCE))
from audit import load_raw
from composition import CALIBRATION, schedules


def counts(line):
    arr = load_raw(SOURCE/"authors/Validation/_Excel"/(line+"_master_fluorescence_results.xlsx"))
    arr = arr[:,1:4,:,:,::2]
    slope, offset = (np.asarray(v)[:,None] for v in CALIBRATION[line])
    signal = arr[:,:,:,1:,:]
    valid = (arr > 0).all(axis=3)
    with np.errstate(invalid="ignore"):
        n = (10.**offset * signal**slope).sum(axis=3)
    return np.where(valid,n,np.nan)


def estimate(data, mix, action):
    # Fit stable mean over time. Use within-week paired well differences for noise.
    n = data[action,mix]
    start, end = n[:,:-1], n[:,1:]
    ratios = end/start
    mean = np.nanmean(ratios)
    points = []
    for j in range(4):
        for u,v in combinations(range(3),2):
            if np.isfinite([ratios[u,j], ratios[v,j]]).all():
                points.append(((ratios[u,j]-ratios[v,j])**2,1/start[u,j]+1/start[v,j]))
    assert len(points) >= 2 and mean > 0
    y,x = np.asarray(points).T
    # The two q values have different units. Each estimates cross-well variability
    # using the same pairs, pooled over weeks within the same drug and mixing ratio.
    return float(mean), float(y.sum()/x.sum()), float(y.mean()/2.)


def propagate(path, pars, seeds):
    n = seeds.copy()
    v1, v2 = np.zeros_like(n), np.zeros_like(n)
    for a in path:
        m, q1, q2 = pars[a]
        v1 = m*m*v1 + q1*n
        v2 = m*m*v2 + q2*(n*n + v2)
        n = m*n
    return v1/seeds**2, v2/seeds**2


def evaluate(line, raw):
    banned = set() if line=="MCF7_PacliR" else set(range(8,14))
    paths = schedules()
    rows, dec, weights = [], [], {}
    for k in range(3):
        param = {a:estimate(raw,k,a) for a in range(1,5)}
        weights[k] = param
        for i in (8,9,10,20,21,22):
            if i in banned or i+3 in banned:
                continue
            two, empirical = [], []
            if any((np.isfinite(raw[p,k,:,0]+raw[p,k,:,-1])).sum()<2 for p in (i,i+3)):
                continue
            # Common origin for comparing order-induced dispersion, so actual seeding
            # differences between the two arms do not determine the predicted direction.
            n_reference = np.array([np.nanmean(raw[1:5,k,:,0])])
            for path in (i,i+3):
                start, end = raw[path,k,:,0], raw[path,k,:,-1]
                valid = np.isfinite(start+end)
                g = end[valid]/start[valid]
                seeds = start[valid]
                v1,v2 = propagate(paths[path],param,seeds)
                rev,_ = propagate(paths[path][::-1],param,seeds)
                v1r,v2r = propagate(paths[path],param,n_reference)
                two.append([float(v1r[0]),float(v2r[0])])
                empirical.append(float(np.var(g,ddof=1)))
                model = {"branching":v1,"shared":v2,"symmetric branching":.5*(v1+rev),"half":.5*(v1+v2)}
                for typ,v in model.items():
                    losses = []
                    for u,w in combinations(range(len(g)),2):
                        d = float(g[u]-g[w])
                        var = float(v[u]+v[w])
                        assert var>0
                        losses.append([.5*(np.log(var)+d*d/var),abs(np.sqrt(var/2)-abs(d)/np.sqrt(2))])
                    rows.append(dict(mix=k,arm=path,method=typ,score=np.mean(losses,axis=0).tolist(),wells=len(g)))
            dec.append(dict(mix=k,pair=i,observed_variances=empirical,predicted=two))
    return rows,dec,weights


def run():
    out, archive = {}, {}
    for line in CALIBRATION:
        raw = counts(line)
        rows,dec,w = evaluate(line,raw)
        tab = {m:np.mean([r["score"] for r in rows if r["method"]==m],axis=0).tolist() for m in {r["method"] for r in rows}}
        diff = np.array([np.diff(t["observed_variances"])[0] for t in dec])
        p = np.array([np.asarray(t["predicted"])[1]-np.asarray(t["predicted"])[0] for t in dec])
        assert np.max(abs(p[:,1])) < 1.e-9
        out[line] = dict(means=tab,n=len(dec),correct=int((diff*p[:,0]>0).sum()),
                         max_shared_order_difference=float(abs(p[:,1]).max()),rows=rows,pairs=dec,parameters=w)
        archive[line] = raw
    Path("scores.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed("observations.npz",**archive)
    print({k:(v["means"],v["correct"],v["n"]) for k,v in out.items()})


if __name__=="__main__":
    run()
