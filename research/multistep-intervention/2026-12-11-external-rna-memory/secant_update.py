"""Week-three observation and increment exchange, with both queried labels outside calibration."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from secant_flow import CAL, GAP, learned, make_bases, operators
from weekly_flow import fit_field, join_symbols, ridge


def fit_paths(x, query):
    mu = x[1]
    basis = make_bases(x)["secant3"]
    z = (x - mu) @ basis
    a, w, c, i, c3, i3 = z
    _, rates, _ = fit_field(z[:4], [np.eye(3)])
    laws, _ = operators(c-i, c3-i3, rates.item())
    on_bias, on = learned(laws["rotate"], [(a,w,GAP),(w,c,1.),(c,c3,1.),(i,i3,1.)])
    off_law = np.eye(3)*np.log(rates.item())
    off_bias, off = learned(off_law, [(w,i,1.)])
    start = (query-mu) @ basis
    cut = on(start,GAP)
    week3 = np.stack([on(on(cut,1.),1.), on(off(cut,1.),1.)])
    return basis, start, week3, (on,off), dict(Lon=laws["rotate"],Loff=off_law,
            bon=on_bias,boff=off_bias,common_cut=cut,train_z=z,mu=mu)


def main(panel, source, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(panel) as v, np.load(source/"fold_0.npz") as f:
        cond, rep, y, names = (v[k] for k in ("condition","rep","log_cpm","gene_symbol"))
        wm, _, markers, na = join_symbols(names,f)
    unique = Counter(names)
    allowed = np.array([bool(g.strip()) and unique[g]==1 for g in names])
    allowed[markers] = False
    assert not np.intersect1d(wm,markers).size
    def row(c, r):
        return np.flatnonzero((cond==c)&(rep==r)).item()
    records = []
    for held in combinations((1,2,3),2):
        train = (set((1,2,3))-set(held)).pop()
        rows = [row(c,train) for c in CAL]
        broad = np.flatnonzero(allowed & (np.expm1(y[rows[:4]]).mean(0)>=1))
        for axis,score in (("wm64",wm),("broad",broad)):
            x = y[np.ix_(rows,score)]
            query = y[np.ix_([row("acute",i) for i in held],score)]
            basis,start,s3,field,save = fit_paths(x,query)
            m = y[np.ix_(rows,markers)]
            mu = x[1]
            z = save["train_z"]
            marker_decoder = ridge(z,m-m[1])
            raw3 = x[4:]
            direct4 = np.stack([x[4]+x[2]-x[1], x[5]+x[3]-x[1]])
            save.update(train_rows=rows,held=held,targets=score,markers=markers,
                        basis=basis,start=start,open_s3=s3,decoder=marker_decoder)
            for n in (na,len(markers)):
                gain = ridge((m-m[1])[:,:n],z)
                direct_gain = ridge((m-m[1])[:,:n],x-mu)
                actual = np.stack([y[np.ix_([row(c,i) for i in held],markers[:n])] for c in ("C3","I3")])
                dz = (actual-m[1,:n]-(s3@marker_decoder)[:,:,:n]) @ gain
                delta_y = (actual-m[4:,None,:n]) @ direct_gain
                save[f"gain{n}"]=gain
                save[f"direct_gain{n}"]=direct_gain
                save[f"obs_increment{n}"]=dz
                for mode,cut in (("open",s3),("pred_swap",start+(s3-start)[:,::-1]),
                                 ("own",s3+dz),("obs_swap",s3+dz[:,::-1])):
                    p3 = mu+cut@basis.T
                    p4 = np.stack([mu+op(cs,1.)@basis.T for op,cs in zip(field,cut)])
                    predictions = [("flow",p3,p4)]
                    if mode != "pred_swap":
                        shift = {"open":0.,"own":delta_y,"obs_swap":delta_y[:,::-1]}[mode]
                        predictions.append(("direct",raw3[:,None,:]+np.zeros_like(p3)+shift,
                                            direct4[:,None,:]+np.zeros_like(p4)+shift))
                    for model,v3,v4 in predictions:
                        key=f"{model}_{mode}_{n}"
                        save[key+"_w3"]=v3
                        save[key+"_w4"]=v4
                        for j,r in enumerate(held):
                            true4={}
                            for k,arm in enumerate("CI"):
                                if arm=="C" and r==3:
                                    continue
                                true4[k]=y[row(arm+"4",r),score]
                                true3=y[row(arm+"3",r),score]
                                for metric,e in (("endpoint",v4[k,j]-true4[k]),
                                                 ("change",(v4[k,j]-v3[k,j])-(true4[k]-true3))):
                                    records.append((axis,r,train,arm,n,model,mode,metric,np.mean(e**2)))
                            if len(true4)==2:
                                e=(v4[0,j]-v4[1,j])-(true4[0]-true4[1])
                                records.append((axis,r,train,"pair",n,model,mode,"branch",np.mean(e**2)))
            np.savez_compressed(out/f"{axis}_train{train}.npz",**save)
    df = pd.DataFrame(records,columns=["axis","label","train","arm","markers","model","mode","metric","mse"])
    df.to_csv(out/"losses.csv",index=False)
    group = ["axis","markers","model","mode","metric"]
    per = df.groupby([*group,"label","arm"]).mse.mean().groupby([*group,"label"]).mean()
    stats = {}
    for keys,v in per.groupby(group):
        stats["/".join(map(str,keys))] = dict(rmse=float(np.sqrt(v.mean())),
                       per_number={str(k[-1]):float(np.sqrt(val)) for k,val in v.items()})
    (out/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","source","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(**vars(p.parse_args()))

