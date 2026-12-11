"""Replay Cuomo forecasts; score actual changes from D2 with disjoint cut aliquots."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-10)


def project(v):
    a = np.atleast_2d(v)
    s = np.sort(a, axis=-1)[:, ::-1]
    theta = (s.cumsum(axis=-1)-1)/np.arange(1,5)
    n = (s > theta).sum(axis=-1)
    out = np.maximum(a-theta[np.arange(len(n)), n-1, None], 0)
    return out.reshape(np.shape(v))


def direct(x, weights, name):
    get = lambda k: weights[name+"_"+k]
    z = (np.atleast_2d(x)-get("center"))/np.where(get("scale")>1e-8,get("scale"),1.)
    tr = get("z_train")
    if get("kind").item() == "rbf":
        k = np.exp(-np.mean((z[:,None,:]-tr)**2,axis=-1)/(2*get("width2")))
    else:
        assert get("kind").item()=="ridge"
        k = z@tr.T/z.shape[1]
    pred = project(k@get("coef")[:-1]+get("coef")[-1])
    return pred[0] if np.ndim(x)==1 else pred


def cdf(x):
    return np.cumsum(x,axis=-1)[...,:3]


def pool_weights(groups, donors):
    weights = np.empty(len(groups))
    for group in np.unique(groups):
        g = groups==group
        for donor in np.unique(donors[g]):
            take = g&(donors==donor)
            weights[take] = 1/(len(set(groups))*len(set(donors[g]))*sum(take))
    return weights


def reconstruct(edges, p, w):
    i,j=p["edges"].T
    role,donor,group=p["split"],p["donor"],p["group"]
    assert np.array_equal(np.flatnonzero(role=="train"),w["train_rows"])
    assert np.array_equal(np.flatnonzero(role=="val"),w["val_rows"])
    for a,b in (("train","test"),("val","test"),("train","val")):
        for unit in (donor,group,p["population"]):
            assert not set(unit[role==a].ravel()).intersection(unit[role==b].ravel())
    with np.load(edges,allow_pickle=False) as f:
        for rows,time in ((i,24),(j,48)):
            assert np.all(f["background_id"][rows]=="Cuomo") and np.all(f["elapsed_hours"][rows]==24)
            assert np.all(f["source_time_hours"][rows]==time)
            assert not np.any(f["event"][rows]) and not np.any(f["active"][rows])
            for key,v in (("group_id",group),("split",role),("source_canonical_donor_id",donor),
                          ("target_canonical_donor_id",donor),("trajectory_id",p["trajectory"])):
                np.testing.assert_array_equal(f[key][rows],v)
        sid,tid=f["source_id"],f["target_id"]
        np.testing.assert_array_equal(tid[i],sid[j])
        np.testing.assert_array_equal(np.column_stack([sid[i],sid[j],tid[j]]),p["population"])
        axis=p["axes"]; train=role=="train"
        so,to=f["source_observed"],f["target_observed"]
        np.testing.assert_array_equal(axis,np.flatnonzero((so[i[train]]&so[j[train]]&to[j[train]]).all(0)))
        np.testing.assert_array_equal(f["feature_names"][axis],w["genes"])
        src,tgt=f["source_x"],f["target_x"]
        sv,tv=f["source_valid"],f["target_valid"]
        days=[[x[row, good[row]][:,axis] for row in rows] for x,good,rows in
              ((src,sv,i),(src,sv,j),(tgt,tv,j))]
        for row,other in zip(i,days[1]):
            np.testing.assert_array_equal(tgt[row,tv[row]][:,axis],other)
    train=np.flatnonzero(role=="train")
    wt=pool_weights(group[train],donor[train]);close(wt,w["train_weight"])
    means=[wt@np.stack([day[r].mean(0,dtype=float) for r in train]) for day in days]
    diff=means[2]-means[0];close(diff/np.linalg.norm(diff),w["axis"])
    values=[[x@w["axis"] for x in day] for day in days]
    left,through=[],[]
    for cut in w["cuts"]:
        left.append(np.mean([sum(v*np.mean(day[r]<cut) for r,v in zip(train,wt)) for day in values]))
        through.append(np.mean([sum(v*np.mean(day[r]<=cut) for r,v in zip(train,wt)) for day in values]))
    targets=np.array([.25,.5,.75])
    assert np.all(np.array(left)<=targets+1e-12) and np.all(np.array(through)>=targets-1e-12)
    bins=[[np.searchsorted(w["cuts"],v,side="left") for v in day] for day in values]
    counts=np.stack([[np.bincount(u,minlength=4) for u in day] for day in bins],axis=1)
    np.testing.assert_array_equal(counts,p["counts"])
    observed=counts/counts.sum(-1,keepdims=True)
    close(observed,p["observed"])
    return observed,bins[1]


def verify_predictions(p,w,report,obs):
    src,mid,end=np.moveaxis(obs,1,0)
    k,l=w["shared24"]
    close(k,l)
    first,second=w["stage24"]
    for matrix in (k,first,second,w["direct48_kernel"][0]):
        close(matrix.sum(1),np.ones(4))
        assert matrix.min()>=-1e-10 and np.max(np.diff(cdf(matrix),axis=0))<1e-7
    pm=src@k
    n=p["counts"][:,1].sum(-1,keepdims=True)
    updated=(16*pm+n*mid)/(16+n)
    close(p["predicted_mid"],pm);close(p["updated_mid"],updated)
    predictions=dict(shared24=pm@k,stage24=src@first@second,
                     direct48_kernel=src@w["direct48_kernel"][0],restart=mid@k,
                     update16=updated@k,skip_first=pm,hold_source=src,hold_mid=mid,
                     stage_mean=np.repeat((w["train_weight"]@end[w["train_rows"]])[None],len(src),0),
                     direct_open=direct(src,w,"direct_open"),
                     direct_observed=direct(np.hstack([src,mid]),w,"direct_observed"))
    err=0.
    for name,pred in predictions.items():
        close(pred,p[name])
        for role in ("test","val","train"):
            mask=p["split"]==role
            wt=pool_weights(p["group"][mask],p["donor"][mask])
            mse=np.mean((cdf(pred[mask])-cdf(end[mask]))**2,axis=-1)
            ref=report["scores"][role][name]["cdf_rmse"]
            got=float(np.sqrt(wt@mse)); close(got,ref);err=max(err,abs(ref-got))
            for g in np.unique(p["group"][mask]):
                sub=p["group"][mask]==g
                close(np.sqrt(np.average(mse[sub],weights=wt[sub])),report["scores"][role][name]["by_pool"][g])
    return err


def main(edges,run,out):
    with np.load(run/"weights.npz",allow_pickle=False) as f: w=dict(f)
    with np.load(run/"predictions.npz",allow_pickle=False) as f: p=dict(f)
    report=json.loads((run/"summary.json").read_text())
    obs,bins=reconstruct(edges,p,w)
    replay_error=verify_predictions(p,w,report,obs)
    test=np.flatnonzero(p["split"]=="test")
    assert len(test)==len(np.unique(p["donor"][test]))==18 and len(np.unique(p["group"][test]))==3
    k=w["shared24"][0]
    src,mid,end=np.moveaxis(obs,1,0)
    pm=src@k
    rows=[]
    for g in np.unique(p["group"][test]):
        ids=test[p["group"][test]==g]
        assert len(ids)>=2
        budget=min(len(bins[i])//2 for i in ids)
        assert budget>0
        halves={}
        for i in ids:
            seed=int.from_bytes(sha256(str(p["population"][i,1]).encode()).digest()[:8],"big")
            order=np.random.default_rng(seed).permutation(len(bins[i]))[:2*budget]
            halves[i]=[np.bincount(bins[i][part],minlength=4)/budget for part in np.split(order,2)]
        for i in ids:
            for j in ids[ids!=i]:
                for turn in (0,1):
                    measurement,score=halves[i][turn],halves[i][1-turn]
                    wrong=halves[j][turn]
                    gain=budget/(16+budget)
                    own=pm[i]+gain*(measurement-pm[i])
                    mixed=pm[i]+gain*(wrong-pm[j]); swap=project(mixed)
                    direct_x=lambda midpt:direct(np.r_[src[i],midpt],w,"direct_observed")
                    arms={
                        "open":(pm[i],pm[i]@k),
                        "open_swap_cut":(pm[j],pm[j]@k),
                        "stage24":(src[i]@w["stage24"][0],p["stage24"][i]),
                        "direct_open_shared_cut":(pm[i],p["direct_open"][i]),
                        "direct48_shared_cut":(pm[i],p["direct48_kernel"][i]),
                        "update16_own":(own,own@k),
                        "update16_swap_innovation":(swap,swap@k),
                        "restart_own":(measurement,measurement@k),
                        "restart_swap_observation":(wrong,wrong@k),
                        "direct_own_observed_cut":(measurement,direct_x(measurement)),
                        "direct_swap_observed_cut":(wrong,direct_x(wrong)),
                        "direct_own_update16_cut":(own,direct_x(measurement)),
                        "hold_mid":(measurement,measurement),
                    }
                    for name,(start,finish) in arms.items():
                        ce,ee=cdf(start-score),cdf(finish-end[i])
                        delta_mse=np.mean((ee-ce)**2)
                        close(delta_mse,np.mean(ce**2)+np.mean(ee**2)-2*np.mean(ce*ee))
                        rows.append((name,g,p["donor"][i],p["donor"][j],turn,budget,
                                     np.mean(ce**2),np.mean(ee**2),delta_mse,np.mean(ce*ee),
                                     int((mixed<0).any()) if name=="update16_swap_innovation" else 0))
    out.mkdir(parents=True,exist_ok=True)
    header=("method","pool","target","partner","input_half","D2_budget","cut_mse","end_mse","change_mse",
            "error_cross","swap_needed_projection")
    with (out/"unit_losses.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)
    methods={}
    for name in sorted({r[0] for r in rows}):
        selected=[r for r in rows if r[0]==name]
        by_pool={};by_donor={}
        for g in sorted({r[1] for r in selected}):
            grp=[r for r in selected if r[1]==g]
            by_pool[str(g)]=np.mean([r[6:10] for r in grp],axis=0)
            for d in sorted({r[2] for r in grp}):
                by_donor[str(d)]=float(np.sqrt(np.mean([r[8] for r in grp if r[2]==d])))
        val=np.mean(list(by_pool.values()),axis=0)
        methods[name]=dict(cut_rmse=np.sqrt(val[0]),end_rmse=np.sqrt(val[1]),change_rmse=np.sqrt(val[2]),
              error_cross=val[3],by_pool_change_rmse={g:np.sqrt(v[2]) for g,v in by_pool.items()},
              by_donor_change_rmse=by_donor,projection_rate=float(np.mean([r[10] for r in selected])))
    info=dict(max_abs_endpoint_replay_error=replay_error,methods=methods,
              split_units={role:report["splits"][role] for role in ("train","val","test")},
              cut_cell_budget_by_pool={str(r[1]):r[5] for r in rows},
              target="D3 distribution minus independently scored D2 distribution in the same lineage/pool",
              aggregation="Uniform pool, then donor, all other donors in same pool, then both half roles",
              caveat="Direct endpoints have no learned cut head. Named shared, observed or update16 cut is imposed. "
                      "Only D1 is supplied to the open endpoint models. No observed alternative action in Cuomo.")
    (out/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("edges","run","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    main(args.edges,args.run,args.out)
