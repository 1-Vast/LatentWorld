"""Real 168-hour WM239A sequence forecasts with matched training targets."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


PATHS = ((("C2",1),("C3",1),("C4",1)), (("I2",0),("I3",1),("I4",0)))
METHODS = ("teacher","joint","expanded","template","carry","direct","last_verified")


def rollout(z, plan, theta):
    path = [z]
    for action in plan:
        r = np.exp(-theta[action,0])
        shift = theta[action,1:]
        path.append(r*path[-1]+shift)
    return np.stack(path)


def source(path):
    with np.load(path,allow_pickle=False) as f:
        expr,labels,rep,t,actions = [f[k] for k in ("log_cpm","condition","rep","elapsed_hours","weekly_actions")]
        genes,gsm=f["gene_id"],f["gsm"]
    idx = {(int(i),str(c)):j for j,(i,c) in enumerate(zip(rep,labels))}
    assert len(idx)==len(rep)
    for p in PATHS:
        for step,(cond,action) in enumerate(p,2):
            for i in (1,2,3):
                if (i,cond) in idx:
                    j=idx[i,cond]
                    assert t[j]==168*step and actions[j,step-1]==action
    return expr,genes,gsm,idx


def features(z,plan):
    ar=np.asarray(plan)*2-1
    return np.r_[z, len(plan)/3, ar.mean(), ar[-1], np.sum(ar[:-1]!=ar[1:])/2]


def work(panel,out):
    expr,gene,gsm,idx=source(panel)
    out.mkdir(exist_ok=True,parents=True)
    counts,global_errors,rows={}, {}, []
    for hold in (1,2,3):
        for max_day in (3,4):
            other = [i for i in (1,2,3) if i != hold]
            allowed = [("W1",())]+[(cond,tuple(a for _,a in path[:k+1]))
                                    for path in PATHS for k,(cond,_) in enumerate(path) if k+2<=max_day]
            train_ids = [idx[r,c] for c,_ in allowed for r in other if (r,c) in idx]
            cols=np.argsort(-expr[train_ids].mean(0),kind="stable")[:2048]
            x=expr[:,cols]
            anchor=x[train_ids].mean(0)
            basis=np.linalg.svd(x[train_ids]-anchor,full_matrices=False)[2][:3].T
            z=(x-anchor)@basis
            edges=[]
            for j,path in enumerate(PATHS):
                for s in other:
                    src=idx[s,"W1"]
                    for k,(label,act) in enumerate(path):
                        if k+2>max_day or (s,label) not in idx:break
                        dest=idx[s,label]
                        plan=tuple(a for _,a in path[:k+1])
                        edges.append((j,k+2,src,dest,idx[s,"W1"],plan))
                        src=dest
            assert not set(e[3] for e in edges)-set(train_ids)
            # Each observed schedule arm and horizon, then its available libraries, are equally weighted.
            keys=[(j,k) for j,k,*_ in edges]
            w=np.sqrt([1/(len(set(keys))*keys.count(c)) for c in keys])
            params={}
            starts=[np.column_stack([np.repeat(v,2),np.zeros((2,3))]).ravel() for v in (.05,.35,1.2,3)]
            low=np.tile([0,-np.inf,-np.inf,-np.inf],2)
            high=np.tile([4,np.inf,np.inf,np.inf],2)
            for arm,weight in (("teacher",0.),("joint",.5),("expanded",1.)):
                def objective(p):
                    theta=p.reshape(2,4)
                    direct=[];free=[]
                    for _,_,prev,actual,start,plan in edges:
                        direct.append(rollout(z[prev],plan[-1:],theta)[-1]-z[actual])
                        free.append(rollout(z[start],plan,theta)[-1]-z[actual])
                    return np.r_[(w[:,None]*np.sqrt(1-weight)*direct).ravel(),
                                 (w[:,None]*np.sqrt(weight)*free).ravel(),np.sqrt(.01)*p[[0,4]]]
                fits=[least_squares(objective,start,bounds=(low,high),max_nfev=500) for start in starts]
                selected=min((f for f in fits if f.success),key=lambda f:f.cost)
                params[arm]=selected.x.reshape(2,4)
            inputs=np.stack([features(z[start],plan) for _,_,_,_,start,plan in edges])
            pre=inputs.mean(0)
            sd=np.maximum(inputs.std(0),.06)
            fit_input=(inputs-pre)/sd
            dist=cdist(fit_input,fit_input,"sqeuclidean")
            width=np.median(dist[dist>1e-12])
            gram=np.exp(-dist/(2*width))
            dz=np.stack([z[dest]-z[start] for _,_,_,dest,start,_ in edges])
            coef=np.linalg.solve(gram + .05*np.diag(1/w**2), dz)
            start = idx[hold,"W1"]
            train_start = z[[idx[r,"W1"] for r in other]].mean(0)
            pred_archive=dict(genes=gene[cols],basis=basis,anchor=anchor,train_gsm=gsm[train_ids],
                              query_gsm=gsm[start],direct_coef=coef,direct_width=width,direct_center=pre,
                              direct_scale=sd,direct_train=fit_input,**params)
            for arm in METHODS:
                output=[]
                for q,path in enumerate(PATHS):
                    plan=tuple(a for _,a in path)
                    names=["W1",*[c for c,_ in path]]
                    available=[int((hold,c) in idx) for c in names]
                    if arm in params:
                        traj=rollout(z[start],plan,params[arm])
                    else:
                        estimates=[]
                        for k,label in enumerate(names[1:],1):
                            if arm=="direct":
                                feat=(features(z[start],plan[:k])-pre)/sd
                                kernel=np.exp(-cdist(feat[None],fit_input,"sqeuclidean")[0]/(2*width))
                                pred=z[start]+kernel@coef
                            else:
                                legal=label if k+1<=max_day else names[max_day-1]
                                refs=[idx[s,legal] for s in other if (s,legal) in idx]
                                pred=z[refs].mean(0)
                                if arm=="carry":
                                    pred=pred+z[start]-train_start
                            estimates.append(pred)
                        traj=np.vstack([z[start],estimates])
                    output.append(traj@basis.T+anchor)
                    scored=output[-1]
                    if available[-1]:
                        old,new=idx[hold,names[2]],idx[hold,names[3]]
                        actual_change=x[new]-x[old]
                        def record(metric,error):
                            rows.append((hold,max_day,arm,metric,q,float(np.mean(error**2))))
                        record("end", scored[-1]-x[new])
                        record("change", scored[-1]-scored[-2]-actual_change)
                        if arm in params:
                            resumed=rollout(z[old],plan[-1:],params[arm])[-1]@basis.T+anchor
                            record("restart",resumed-x[new])
                            wrong=[rollout(z[idx[r,names[2]]],plan[-1:],params[arm])[-1]@basis.T+anchor
                                   for r in other]
                            rows.extend((hold,max_day,arm,"restart_swap",q,float(np.mean((r-x[new])**2))) for r in wrong)
                            pred_archive[arm+"_restart_"+str(q)]=resumed
                            pred_archive[arm+"_swap_"+str(q)]=wrong
                        else:
                            matching=[(prev,dest,wj) for edge,wj in zip(edges,w)
                                      for _,_,prev,dest,_,schedule in (edge,) if schedule[-1]==plan[-1:][0]]
                            if arm=="last_verified":
                                trend=np.average([z[dest]-z[prev] for prev,dest,_ in matching],axis=0,
                                                 weights=[v*v for _,_,v in matching])
                                record("restart", (z[old]+trend)@basis.T+anchor-x[new])
                if all((hold,a) in idx for a in ("C4","I4")):
                    err=output[0][-1]-output[1][-1]-(x[idx[hold,"C4"]]-x[idx[hold,"I4"]])
                    rows.append((hold,max_day,arm,"branch",-1,float(np.mean(err**2))))
                pred_archive[arm]=output
            np.savez_compressed(out/f"hold{hold}_max{max_day}.npz",**pred_archive)
    for day in (3,4):
        summary={}
        for arm in METHODS:
            metrics=sorted(set(row[3] for row in rows if row[1:3]==(day,arm)))
            stat={}
            for metric in metrics:
                blocks={}
                for hold in (1,2,3):
                    bucket=[r[-1] for r in rows if r[:4]==(hold,day,arm,metric)]
                    if bucket:blocks[hold]=float(np.mean(bucket))
                stat[metric]=dict(rmse=np.sqrt(np.mean(list(blocks.values()))),
                                  by_author_number={k:np.sqrt(v) for k,v in blocks.items()})
            summary[arm]=stat
        global_errors[day]=summary
    (out/"summary.json").write_text(json.dumps(global_errors,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    work(args.input,args.out)
