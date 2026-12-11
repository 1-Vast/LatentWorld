"""Execute a future readout on anonymous midpoint states and query one cross-time link."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from pooled import DATA, Smooth


def stable(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8],"little")


def edge_min(cost):
    row,col=linear_sum_assignment(cost)
    base=cost[row,col].sum()
    increases=cost[:,col]-cost[row,col][:,None]
    dist=increases.copy()
    for k in range(len(col)):
        dist=np.minimum(dist,dist[:,k,None]+dist[k,None,:])
    conditional=np.empty_like(cost)
    conditional[:,col]=base+increases+dist.T
    return base,conditional


def forced_plan(cost, i, j):
    rows=np.delete(np.arange(len(cost)),i)
    cols=np.delete(np.arange(len(cost)),j)
    p,q=linear_sum_assignment(cost[np.ix_(rows,cols)])
    plan=np.empty(len(cost),int)
    plan[rows[p]]=cols[q]
    plan[i]=j
    return plan


def mix_point(values,i,j):
    # Expected remaining cost under a uniformly chosen compatible matching.
    s=values.sum()-values[i].sum()-values[:,j].sum()+values[i,j]
    return values[i,j]+s/(len(values)-1)


def arm_stats(cost, similarity, pi):
    n=len(cost);idx=np.arange(n)
    lo,L=edge_min(cost)
    neg,U=edge_min(-cost); hi=-neg;U=-U
    width=(U-L).max(1)
    ia=int(np.argmin(np.round(width,10)))
    # The row heuristic ignores competition for midpoint identities.
    ih=int(np.argmax(np.round(cost.max(1)-cost.min(1),10)))
    j=pi[ia]; h=pi[ih]
    unif=mix_point(cost,ia,j)
    ot=cost[idx,forced_plan(similarity,ia,j)].sum()
    oracle=cost[idx,pi].sum()
    allrows=np.column_stack((L[idx,pi],U[idx,pi]))
    amin=cost.min(1);amax=cost.max(1)
    # A known link also excludes its column from every other row in this independent-box control.
    known=np.delete(idx,ia);unused=np.delete(idx,j)
    block=cost[np.ix_(known,unused)]
    box=[cost[ia,j]+block.min(1).sum(),cost[ia,j]+block.max(1).sum()]
    fixed_points=np.full((1,2),unif)
    return {"none":[[lo,hi]],"active":allrows[[ia]],"row":allrows[[ih]],"random":allrows,
            "independent": [box],"ot":[[ot,ot]],"uniform":fixed_points,
            "oracle":[[oracle,oracle]]},dict(oracle=oracle,active=ia,heuristic=ih,
                    active_worst=width[ia],row_worst=width[ih],random_worst=width.mean(),
                    raw_width=hi-lo,unmatched_box=(amax-amin).sum())


def measures(data, groups, queries, fit, name, history):
    x,m,y=data["full"].transpose(1,0,2)
    tr=np.asarray(fit,int)
    inverse,counts=np.unique(groups[tr],return_counts=True)
    w=1/counts[np.searchsorted(inverse,groups[tr])]
    h=Smooth(x[tr],y[tr],w,("linear",.3))
    middle=Smooth(x[tr],m[tr],w,("linear",.3))
    joint=Smooth(np.hstack((x[tr],m[tr])),y[tr],w,("radial",.3))
    # Train-only stable scale, PCs receive no test-time orientation information.
    offset=np.zeros_like(y[tr])
    for g in inverse:
        keep=groups[tr]==g
        offset[keep]=y[tr][keep].mean(0)
    centered=(y[tr]-offset)*np.sqrt(w[:,None])
    _,_,axes=np.linalg.svd(centered,full_matrices=False)
    basis=axes[:4].T
    scale=np.maximum(np.sqrt(np.average(((y[tr]-offset)@basis)**2,axis=0,weights=w)),1.e-4)
    basis=basis/scale
    mid_sd=m[tr].std(0).clip(.1)
    results={}
    for g,ix in queries.items():
        if len(ix)<2:continue
        n=len(ix)
        rng=np.random.default_rng(stable(name+str(g)) % 2**32)
        perm=rng.permutation(n)
        pi=np.argsort(perm)
        # Middle identities enter assignment scoring only after query choice; columns are anonymized.
        xx=x[ix]; mm=m[ix][perm]
        sim=cdist(middle(xx)/mid_sd,mm/mid_sd,"sqeuclidean")
        future=joint(np.column_stack((np.repeat(xx,n,axis=0),np.tile(mm,(n,1)))))@basis
        future=future.reshape(n,n,-1)
        origin=h(xx)@basis
        target=y[ix]@basis
        tasks=[]
        for j in range(4):
            order=np.argsort(origin[:,j],kind="stable")
            coeff=np.empty(n);k=n//2
            coeff[order[:k]]=-1/k;coeff[order[k:]]=1/(n-k)
            costs=future[:,:,j]*coeff[:,None]
            arms,diagnostic=arm_stats(costs,sim,pi)
            base=coeff@origin[:,j]
            arms["history"]=[[base,base]]
            truth=float(coeff@target[:,j])
            if history:
                history.append(np.array([len(ix),j,truth]))
            tasks.append(dict(arms={a:np.asarray(v).tolist() for a,v in arms.items()},
                              diag=diagnostic,truth=truth))
        results[str(g)]=tasks
    return results


def quantile(scores,coverage):
    ix=int(np.ceil(coverage*(len(scores)+1)))-1
    if ix>=len(scores):
        return None
    return np.sort(scores)[ix]


def interval_score(lower,upper,y,level):
    return upper-lower+2/(1-level)*(np.maximum(lower-y,0)+np.maximum(y-upper,0))


def evaluate(trainres,test):
    metrics={}
    for label in test[0]["arms"]:
        z={k:[] for k in ("structural_coverage","structural_width","point_error","raw_coverage")}
        for level in (.5,.75):
            for stat in ("cover","width","interval_score"):
                z[f"{level}_{stat}"]=[]
        for k,t in enumerate(test):
            candidates=np.array(t["arms"][label]);l,u=candidates.T
            y=t["truth"];o=t["diag"]["oracle"]
            z["structural_coverage"].append(np.mean((l<=o+1.e-8)&(u>=o-1.e-8)))
            z["structural_width"].append(np.mean(u-l))
            z["point_error"].append(np.mean(np.abs((l+u)/2-y)))
            z["raw_coverage"].append(np.mean((l<=y)&(y<=u)))
            # Calibration pools always contribute one score, including random query policy.
            # A single reproducible random link per calibration pool is paired with all held random links in evaluation.
            scores=[]
            for group,tasks in trainres.items():
                record=tasks[k]
                bounds=np.asarray(record["arms"][label])
                a,b=bounds[stable((group,k,42))%len(bounds)]
                scores.append(max(a-record["truth"],record["truth"]-b))
            for level in (.5,.75):
                radius=quantile(scores,level)
                if radius is None:continue
                mid=(l+u)/2
                lower=np.minimum(l-radius,mid);upper=np.maximum(u+radius,mid)
                z[f"{level}_cover"].append(np.mean((lower<=y)&(y<=upper)))
                z[f"{level}_width"].append(np.mean(upper-lower))
                z[f"{level}_interval_score"].append(np.mean(interval_score(lower,upper,y,level)))
        metrics[label]={k:float(np.mean(v)) for k,v in z.items() if len(v)}
    return metrics


def run(study,out):
    d=np.load(DATA/(study+".npz"))
    groups=d["culture"]; donors=d["donor"]
    allgroups=np.unique(groups)
    rows=np.arange(len(groups))
    results={};metrics={}; splits={}
    for test in allgroups:
        held=rows[groups==test]
        if len(held)<2:continue
        permissible=~np.isin(donors,donors[held])
        others=sorted([g for g in allgroups if g!=test and np.sum((groups==g)&permissible)>=2],
                      key=lambda g: stable((study,str(g),918)))
        nc=5 if len(allgroups)>12 else 4
        cal={g:rows[(groups==g)&permissible] for g in others[:nc]}
        forbidden=np.unique(np.r_[held,np.concatenate(list(cal.values()))])
        fit=rows[(~np.isin(groups,groups[forbidden])) & (~np.isin(donors,donors[forbidden]))]
        assert len(fit)>=8 and len(np.unique(groups[fit]))>=3
        batch=measures(d,groups,{**cal,test:held},fit,study,[])
        current=batch.pop(str(test))
        metrics[str(test)]=evaluate(batch,current)
        results[str(test)]=dict(test=current,calibration=batch)
        splits[str(test)]=dict(fit=fit.tolist(),test=held.tolist(),calibration={str(g):v.tolist() for g,v in cal.items()})
    summary={}
    for arm in next(iter(metrics.values())):
        rows0=[v[arm] for v in metrics.values()]
        summary[arm]={k:float(np.mean([v[k] for v in rows0 if k in v])) for k in rows0[0]}
    folder=out/study;folder.mkdir(parents=True,exist_ok=True)
    (folder/"all.json").write_text(json.dumps(results))
    (folder/"splits.json").write_text(json.dumps(splits))
    report=dict(n=len(metrics),summary=summary,sources=metrics)
    (out/(study+".json")).write_text(json.dumps(report,indent=2))
    print(study,len(metrics))
    for arm,v in summary.items():
        print(arm,np.round([v["structural_coverage"],v["structural_width"],v["0.75_cover"],v["0.75_width"],v["0.75_interval_score"]],4))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("out",type=Path);q=parser.parse_args()
    for name in ("cuomo","jerber"):run(name,q.out)
