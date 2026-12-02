"""Recompute contextual controls from measured inputs and fit a matched two-day direct baseline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def check(actual,expected,tol=1e-9):
    np.testing.assert_allclose(actual,expected,atol=tol,rtol=0)


def row_error(a,b):
    return np.sqrt(np.square(a-b).mean(-1))


def macro(e,ids):
    by={str(i):float(e[ids==i].mean()) for i in sorted(set(ids))}
    return by,float(np.mean(list(by.values())))


def split_matrix(values,row,stage,units,seed):
    rng=np.random.default_rng(seed)
    n=len(units)
    arm_rows=[[np.nonzero((row==i)&(stage==s))[0] for s in (3,4)] for i in units]
    distances=np.zeros((n,n))
    for _ in range(100):
        half=np.empty((n,2,2,values.shape[-1]))
        for i,arms in enumerate(arm_rows):
            for j,positions in enumerate(arms):
                order=rng.permutation(positions)
                cut=(len(order)+1)//2
                half[i,j,0]=values[order[:cut]].mean(0)
                half[i,j,1]=values[order[cut:]].mean(0)
        contrast=half[:,0]-half[:,1]
        cross=row_error(contrast[:,None,0],contrast[None,:,1])
        distances+=(cross.T+cross)*.005
    eye=np.eye(n,dtype=bool)
    own=float(np.trace(distances)/n)
    other=float(distances[~eye].mean())
    perm_scores=[distances[np.arange(n),rng.permutation(n)].mean() for i in range(4999)]
    p=(1+np.count_nonzero(np.asarray(perm_scores)<=own))/5000
    return distances,dict(own=own,wrong=other,own_minus_wrong=own-other,p_one_sided=p)


def measurement(args):
    raw,frozen=read(args.cells),read(args.clone_panel)
    pred=read(args.measurement/"predictions.npz")
    report=json.loads((args.measurement/"measurement.json").read_bytes())
    ids,st,r,x=raw["clone"],raw["stage"],raw["row"],raw["x"]
    assert len(np.unique(raw["cell"]))==len(x) and np.isfinite(x).all()
    ix=np.flatnonzero(np.isin(frozen["clone"],ids))
    np.testing.assert_array_equal(frozen["clone"][ix],ids)
    np.testing.assert_array_equal(raw["gene"],frozen["gene_idx"])
    np.testing.assert_array_equal(pred["clone"],ids)
    counts=np.zeros((len(ids),5),int)
    np.add.at(counts,(r,st),1)
    for known in (raw["counts"],frozen["count"][ix],pred["cell_counts"]):
        np.testing.assert_array_equal(counts,known)
    means=np.zeros((len(ids),5,x.shape[1]))
    for i,j in np.argwhere(counts>0):
        means[i,j]=x[(r==i)&(st==j)].mean(0)
    maxerr=float(np.max(np.abs(means-frozen["x"][ix])))
    assert maxerr<1e-7
    y=means[:,3]-means[:,4]
    check(y,pred["truth"])
    d4=counts[:,1:3].min(1)>0
    eligible=counts[:,3:5].min(1)>0
    repeat=counts[:,3:5].min(1)>1
    assert (len(ids),eligible.sum(),(eligible & (counts[:,0]==1)).sum(),(d4&eligible).sum(),repeat.sum())==(143,44,30,15,11)
    strata=2*d4.astype(int)+eligible
    expected_fold=np.empty(len(ids),int)
    for s in np.unique(strata):
        ordered=sorted(np.flatnonzero(strata==s), key=lambda i: sha256(f"v4-outer/{ids[i]}".encode()).digest())
        for rank,i in enumerate(ordered):expected_fold[i]=rank%5
    np.testing.assert_array_equal(expected_fold,pred["fold"])
    for f in range(5):
        use=(expected_fold==f)&eligible
        common=y[(expected_fold!=f)&eligible].mean(0)
        check(pred["common"][use],np.broadcast_to(common,pred["common"][use].shape))
    checks=0
    for label,mask in (("all",eligible),("more_than_one_origin_cell",eligible&(counts[:,0]>1)),("observed_d4",eligible&d4)):
        expected=report["performance"][label]
        assert expected["n"]==mask.sum()
        err={k:row_error(pred[k][mask],y[mask]) for k in expected["rmse"]}
        for k,e in err.items():
            check(e.mean(),expected["rmse"][k]); checks+=1
        for k,v in expected["set_minus"].items():
            paired=err["set_sd"]-err[k]
            samples=np.random.default_rng(817).integers(0,len(paired),(5000,len(paired)))
            check(paired.mean(),v["mean"])
            check(np.quantile(paired[samples].mean(1),[.025,.975]),v["ci95"])
    units=np.flatnonzero(repeat)
    np.testing.assert_array_equal(ids[units],report["repeatability"]["clone"])
    mat,primary=split_matrix(x,r,st,units,9771)
    check(mat,pred["half_distance"])
    for k,v in primary.items():check(v,report["repeatability"][k])
    _,new_seed=split_matrix(x,r,st,units,20261203)
    return dict(source_cells=len(x),source_clones=len(ids),source_reconstruction_maxerr=maxerr,mean_scores=checks,
                all_split_matrix_entries=int(mat.size),reproduced=primary,independent_100_splits=new_seed,
                two_seeds_same_sign=bool(np.sign(primary["own_minus_wrong"])==np.sign(new_seed["own_minus_wrong"])))


def shrink_fit(x,y,w):
    w=w/w.sum()
    gram=(x.T*w)@x
    return np.linalg.solve(gram+np.eye(len(gram))*max(1e-12,np.trace(gram)),(x.T*w)@y)


def clock_checks(args):
    sys.path.insert(0,str(args.core))
    from src.world.physical_time import StageClock
    d=read(args.panels)
    x=d["Cuomo_x"].astype(float)
    group,split=d["Cuomo_group"],d["Cuomo_split"]
    tr=x[split=="train"]
    gt=group[split=="train"]
    w=np.array([1/np.count_nonzero(gt==j) for j in gt])
    ref=np.einsum("n,ntg->tg",w/w.sum(),tr)
    r=tr-ref
    g=x.shape[-1]
    one_all=shrink_fit(r[:,:-1].reshape(-1,g),r[:,1:].reshape(-1,g),np.repeat(w,3))
    one=[shrink_fit(r[:,i],r[:,i+1],w) for i in range(3)]
    two_all=shrink_fit(r[:,:2].reshape(-1,g),r[:,2:].reshape(-1,g),np.repeat(w,2))
    two=[shrink_fit(r[:,i],r[:,i+2],w) for i in range(2)]
    names=[f"axis_{i}" for i in range(g)]
    clock=StageClock.fit(tr,[0.,24.,48.,72.],feature_names=names,condition_id="Cuomo")
    original=json.loads((args.clock/"clock.json").read_bytes())
    saved=read(args.clock/"clock.npz")
    configs=[(carry,specific) for carry in (0.,.25,.5,.75,1.) for specific in (0.,.5,1.) if carry<1 or specific==0.]
    check(configs,original["configs"])

    def queries(role):
        held=x[split==role]
        source=held[:,:2].transpose(1,0,2).reshape(-1,g)
        middle=held[:,1:3].transpose(1,0,2).reshape(-1,g)
        target=held[:,2:].transpose(1,0,2).reshape(-1,g)
        ids=np.tile(group[split==role],2)
        obs=clock.rollout(torch.tensor(source),[24.,24.],feature_names=names,condition_id="Cuomo",
                          encode=lambda x,i:x,step=lambda z,dt:z,decode=lambda z,i:z)
        assert obs.start_stages.tolist()==[0,1]
        return source,middle,target,ids,obs.probability

    def predictions(q,c,with_controls=False):
        source,middle,y,ids,mass=q
        rho,specific=c
        first=source[:,None]-ref[:2]
        step=np.stack([rho*np.eye(g)+(1-rho)*(specific*k+(1-specific)*one_all) for k in one])
        direct=np.stack([rho*np.eye(g)+(1-rho)*(specific*k+(1-specific)*two_all) for k in two])
        advance=lambda a,b:np.einsum("nsi,sij->nsj",a,b)
        mix=lambda v:np.einsum("ns,nsg->ng",mass,v)
        mid=advance(first,step[:2])
        end=advance(mid,step[1:])+ref[2:]
        results=dict(own=mix(end),matched_direct=mix(advance(first,direct)+ref[2:]))
        if with_controls:
            results.update(common=mass@ref[2:],uniform=end.mean(1),
                           carried_only=mix(advance(first,step[1:])+ref[2:]),
                           restart=mix(advance(middle[:,None]-ref[1:3],step[1:])+ref[2:]),
                           direct=mix(advance(first,np.stack(two))+ref[2:]))
            actual=np.repeat([0,1],len(ids)//2)
            updates=mid-first
            wrong=[]
            for i in range(len(ids)):
                peers=(ids==ids[i]) & (actual==actual[i]) & (np.arange(len(ids))!=i)
                z=advance(first[i:i+1]+updates[peers],step[1:])+ref[2:]
                pred=np.einsum("s,nsg->ng",mass[i],z)
                wrong.append(row_error(pred,y[i]).mean())
            results["swap_error"]=np.array(wrong)
        return results

    dev=queries("dev")
    baseline_scores,open_scores=[],[]
    for c in configs:
        pp=predictions(dev,c)
        open_scores.append(macro(row_error(pp["own"],dev[2]),dev[3])[1])
        baseline_scores.append(macro(row_error(pp["matched_direct"],dev[2]),dev[3])[1])
    check(open_scores,original["development"])
    best_direct=configs[int(np.argmin(baseline_scores))]
    best_open=configs[int(np.argmin(open_scores))]
    check(best_open,original["selected"])
    test=queries("test")
    source,middle,y,ids,mass=test
    prediction=predictions(test,best_open,True)
    np.testing.assert_array_equal(ids,saved["groups"])
    np.testing.assert_array_equal(np.repeat([0,1],len(ids)//2),saved["actual"])
    check(y,saved["target"]);check(mass,saved["posterior"])
    for k in ("own","uniform","common","carried_only","restart","direct"):
        check(prediction[k],saved[k])
        by,m=macro(row_error(prediction[k],y),ids)
        check(m,original["macro"][k])
        for name,v in by.items():check(v,original["groups"][k][name])
    check(prediction["swap_error"],saved["swap_rmse"])
    check(macro(prediction["swap_error"],ids)[1],original["macro"]["swap_update"])
    direct_pred=predictions(test,best_direct)["matched_direct"]
    dby,direct_score=macro(row_error(direct_pred,y),ids)
    _,orig=macro(row_error(prediction["own"],y),ids)
    per={k:float(v-original["groups"]["own"][k]) for k,v in dby.items()}
    np.savez_compressed(args.out.with_name("matched_direct.npz"),source=source,truth=y,groups=ids,posterior=mass,
                        candidates=np.array(configs),development=np.array(baseline_scores),prediction=direct_pred)
    return dict(queries=len(ids),groups=len(dby),matched_direct_candidates=len(configs),configs=configs,
                direct_development=baseline_scores,selected_direct=best_direct,selected_rollout=best_open,
                matched_direct=direct_score,rollout=orig,old_fixed_direct=original["macro"]["direct"],
                direct_by_group=dby,direct_minus_rollout=per,
                status="Post-hoc comparator with 13 validation decisions. No test label used for tuning.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cells","clone-panel","measurement","core","panels","clock","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(measurement=measurement(args),clock=clock_checks(args))
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"repeat":report["measurement"]["independent_100_splits"],
                      "direct":report["clock"]["matched_direct"],"rollout":report["clock"]["rollout"]}))


if __name__=="__main__":
    main()
