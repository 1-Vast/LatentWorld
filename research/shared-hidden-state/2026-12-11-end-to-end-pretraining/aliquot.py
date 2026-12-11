"""Do repeatable RNA coordinates transfer across a physically observed trajectory?"""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from atlas_forecast import load, rank8, stage_residual
from natural_kernel import balance


def panel(path,meta,cols):
    names=("source","target")
    bags={}
    with np.load(path,allow_pickle=False) as f:
        for phase in names:
            data=f[phase+"_x"][:,:,cols]
            valid=f[phase+"_valid"]
            for i,k in enumerate(meta[phase+"_id"]):
                x=data[i,valid[i]]
                if k in bags:
                    np.testing.assert_array_equal(bags[k],x)
                else:
                    bags[k]=x
    study,pool,_,_,_,_,_,t,h=meta.values()
    keys={(side,i):(str(g),str(s),float(clock)) for side,clocks in
          (("source",t),("target",t+h))
          for i,(g,s,clock) in enumerate(zip(pool,study,clocks))}
    groups={}
    for (s,i),g in keys.items():
        n=len(bags[meta[s+"_id"][i]])//2
        assert n>0
        groups[g]=min(n,groups.get(g,n))
    halves={}
    for (s,i),g in keys.items():
        k=meta[s+"_id"][i]
        if k in halves:continue
        n=groups[g]
        rng=np.random.default_rng(int.from_bytes(sha256(str(k).encode()).digest()[:8],"big"))
        order=rng.permutation(len(bags[k]))
        halves[k]=bags[k][order[:2*n]].reshape(2,n,len(cols)).mean(1)
    result=[np.stack([halves[k] for k in meta[s+"_id"]]) for s in names]
    return result,groups


def ridge(train_x,train_y,w,lam):
    return np.linalg.solve(train_x.T@(w[:,None]*train_x)+lam*np.eye(train_x.shape[1]),
                           train_x.T@(w[:,None]*train_y))


def direct(x,y,train,val,pools,donors):
    # A fold never uses validation or test rows as kernel centers.
    w=balance(pools[train],donors[train])
    wv=balance(pools[val],donors[val])
    centers=x[train]
    raw=cdist(x,centers,"sqeuclidean")
    positives=raw[train][raw[train]>1e-12]
    width=np.median(positives) if len(positives) else 1.
    best=None
    for k,mat in (("ridge",x@centers.T/x.shape[1]),("rbf",np.exp(-raw/(2*width)))):
        for lam in (.001,.01,.1,1.,10.):
            coef=np.linalg.solve(mat[train]+np.diag(lam/w),y[train])
            est=mat@coef
            err=wv@np.mean((est[val]-y[val])**2,axis=1)
            if best is None or err<best[0]:
                best=err,k,lam,coef,est
    return best,width


def stat(err,w):
    return float(np.sqrt(w@np.mean(err**2,axis=1)))


def run():
    out=Path("runs/aliquot");out.mkdir(exist_ok=True,parents=True)
    folder=Path("/root/autodl-tmp")
    atlas=folder/"lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz"
    raw=folder/"lcw_corpora_20261204/large/temporal/edges.npz"
    m,full_x,full_y,a,b,static=load(raw,atlas)
    _,(ref_x,ref_y)=stage_residual(m,full_x,full_y)
    (src,tgt),groups=panel(raw,m,np.r_[a,b])
    d,cohort,unit,split,sid,tid,traj,t,h=m.values()
    pairs=[]
    for k in np.unique(traj):
        rows=np.flatnonzero(traj==k)
        rows=rows[np.argsort(t[rows])]
        pairs.extend((i,j) for i,j in zip(rows[:-1],rows[1:]) if tid[i]==sid[j])
    i,j=np.array(pairs).T
    np.testing.assert_array_equal(tgt[i],src[j])
    np.testing.assert_array_equal(split[i],split[j])
    np.testing.assert_array_equal(unit[i],unit[j])
    X=src-ref_x[:,None,:]
    Y=tgt-ref_y[:,None,:]
    tr=split=="train"
    train,val,test=[split[i]==k for k in ("train","val","test")]
    w=balance(cohort[tr],unit[tr])
    c=lambda x,y:x.T@(w[:,None]*y)
    scale=np.maximum(np.std(X[tr,:,:len(a)].mean(1),axis=0),.05)
    enc,tar=X[:,:,:len(a)]/scale,Y[:,:,:len(a)]/scale
    xr,yr=X[:,:,len(a):],Y[:,:,len(a):]
    x0,x1=enc[tr].transpose(1,0,2)
    cxy=(c(x0,yr[tr,0])+c(x1,yr[tr,1]))/2
    cross=(c(x0,x1)+c(x1,x0))/2
    overall=(c(x0,x0)+c(x1,x1))/2
    val0,U=np.linalg.eigh(overall)
    base=(U*(np.maximum(val0,0)+.1)**(-.5))@U.T
    frac,V=np.linalg.eigh(base@cross@base)
    # The residual cross-half operator can have negative empirical eigenvalues.
    reproducibility=(V*np.sqrt(np.clip(frac,0,1)))@V.T
    aware=base@reproducibility@base
    future=cxy@cxy.T
    eig=np.linalg.eigh(aware@future@aware)[1][:,-8:]
    basis={"static":rank8(static/np.outer(scale,scale)),"future":rank8(future),
           "reproducible":rank8(cross),"future_reproducible":eig}
    artifacts,weights,report={}, {}, {}
    groups_test={name:test&(d[i]==name) for name in np.unique(d)}
    groups_test["all"]=test
    for method,B in [*basis.items(),("full",np.eye(len(a)))]:
        zz,ee=enc@B,tar@B
        same_time=(zz[tr,0].T@(w[:,None]*zz[tr,1]))
        var=((zz[tr,0]**2+zz[tr,1]**2)/2)
        mean_reliability=np.trace(same_time)/np.sum(w@var)
        for half in (0,1):
            key=f"{method}_{half}"
            start,mid=zz[i,half],zz[j,half]
            target=yr[j,1-half]
            (risk,kind,l,alpha,endpoint),width=direct(start,target,train,val,cohort[i],unit[i])
            weights[key+"_direct_dual"]=alpha
            weights[key+"_direct_features"]=start[train]
            weights[key+"_direct_width"]=width
            results={"direct":endpoint,"default":np.zeros_like(endpoint)}
            if method!="full":
                reader=ridge(np.r_[zz[tr,half],ee[tr,half]], np.r_[xr[tr,1-half],yr[tr,1-half]],np.tile(w/2,2),.02)
                time=h[tr]/24
                rate=np.array([minimize_scalar(lambda r:w@((x*np.exp(-r*time)-y)**2),
                                    bounds=(0,6),method="bounded").x for x,y in zip(zz[tr,half].T,ee[tr,half].T)])
                a1=np.exp(-h[i,None]*rate/24); a2=np.exp(-h[j,None]*rate/24)
                zcut=start*a1
                predcut=zcut@reader
                updated=(zcut+mid)/2
                results["open"]=(zcut*a2)@reader
                results["updated"]=(updated*a2)@reader
                results["restart"]=(mid*a2)@reader
                results["actual_second_change_open"]=results["open"]-predcut
                results["actual_second_change_updated"]=results["updated"]-updated@reader
                weights[key+"_rate"]=rate
                weights[key+"_reader"]=reader
                artifacts[key+"_predicted_cut"]=zcut
            arms={name:{} for name in groups_test}
            for name,pred in results.items():
                reference=target-xr[j,1-half] if name.startswith("actual_second_change_") else target
                for study,testset in groups_test.items():
                    wv=balance(cohort[i[testset]],unit[i[testset]])
                    arms[study][name]=stat(pred[testset]-reference[testset],wv)
                artifacts[key+"_"+name]=pred
            own,swaps=[] , []
            if method!="full":
                for id_ in np.flatnonzero(test):
                    peer=np.flatnonzero(test&(cohort[i]==cohort[i[id_]])&(t[i]==t[i[id_]])&(unit[i]!=unit[i[id_]]))
                    if not len(peer):continue
                    # Every peer uses the same number of cells within its pool and stage.
                    wrong=(start[peer]*a1[id_]*a2[id_])@reader
                    own.append((id_,np.mean((results["open"][id_]-target[id_])**2)))
                    swaps.append(np.mean((wrong-target[id_])**2))
                ids=np.array([x[0] for x in own])
                wtest=balance(cohort[i[ids]],unit[i[ids]])
                swap_scores=dict(n=len(ids),own=float(np.sqrt(wtest@[x[1] for x in own])),
                                 wrong=float(np.sqrt(wtest@swaps)))
            else:swap_scores=None
            report[key]=dict(mean_training_cross_half=mean_reliability,observed=arms,
                             direct_method=kind,direct_penalty=l,swap=swap_scores)
    np.savez_compressed(out/"weights.npz",**weights,**basis,x_signal=cross,x_input_cov=overall)
    np.savez_compressed(out/"predictions.npz",first=i,second=j,split=split[i],pool=cohort[i],
                        donor=unit[i],actual=yr[j],**artifacts)
    (out/"summary.json").write_text(json.dumps(dict(scores=report,aliquot_group_budget_counts={
        str(n):int(sum(v==n for v in groups.values())) for n in sorted(set(groups.values()))}),
        ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
