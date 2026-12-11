"""Apply the same auxiliary objective to measured LARRY cytokine branches."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from joint_encoder import DIM,STEPS,adam,retract,tangent
from teacher import fit_reference,project


def simplex(z):
    order=np.sort(z,axis=-1)[:,::-1]
    running=np.cumsum(order,axis=-1)-1.
    level=np.arange(1,z.shape[-1]+1)
    count=(order-running/level>0).sum(axis=1)
    return np.maximum(z-running[np.arange(len(z)),count-1,None]/count[:,None],0)


def objective(q,r,x,w,dt,a,y,aux,amount,cov):
    rate=np.exp(r)[a]
    g=np.exp(-dt[:,None]*rate)
    state=x@q
    z=state*g
    F=z.T*w
    head=np.linalg.solve(F@z+.01*np.eye(DIM),F@y)
    err=z@head-y
    loss=w@np.mean(err**2,axis=1)
    derivative=2*w[:,None]*(err@head.T)/y.shape[1]
    fut=dt>0
    ww=w[fut]/w[fut].sum()
    ff=z[fut]-ww@z[fut]
    v=(aux-ww@aux)/np.maximum(np.sqrt(ww@((aux-ww@aux)**2)),.02)
    head_aux=np.linalg.solve((ff.T*ww)@ff+.01*np.eye(DIM),(ff.T*ww)@v)
    extra=ff@head_aux-v
    derivative[fut]+=amount*2*ww[:,None]*(extra@head_aux.T)/aux.shape[1]
    raw_q=x.T@(derivative*g)-2*cov@q
    g_r=derivative*state*g*(-dt[:,None]*rate)
    rr=np.stack([g_r[a==b].sum(0) for b in (0,1)])
    return raw_q,rr,head,head_aux,float(loss)


def fit(q0,x,w,t,a,y,aux,cov,amount):
    q=q0.copy()
    r=np.full((2,DIM),np.log(.04))
    qm,qv=np.zeros_like(q),np.zeros_like(q)
    rm,rv=np.zeros_like(r),np.zeros_like(r)
    for it in range(1,STEPS+1):
        g,h,R,H,_=objective(q,r,x,w,t,a,y,aux,amount,cov)
        dq=adam(tangent(q,g,0),qm,qv,it)
        q=retract(q,-.0025*tangent(q,dq,0),0)
        r=np.clip(r-.025*adam(h,rm,rv,it),-10,2)
    _,_,R,H,loss=objective(q,r,x,w,t,a,y,aux,amount,cov)
    return q,r,R,H,loss


def finalize(raw,n_rna,offset,scale):
    a=raw*scale+offset
    return np.c_[a[:,:n_rna],simplex(a[:,n_rna:])]


def run(panel,out):
    with np.load(panel,allow_pickle=False) as f:
        source,clone,phase,fate,genes=(f[k] for k in ("x","clone","phase","fate","gene"))
    out.mkdir(exist_ok=True,parents=True)
    panel_order=np.argsort([sha256(s.encode()).hexdigest() for s in genes])
    use,readout=panel_order[:46],panel_order[46:]
    groups={}
    for stage in range(5):
        idx=np.flatnonzero(phase==stage)
        order=idx[np.argsort(clone[idx],kind="stable")]
        keys,first=np.unique(clone[order],return_index=True)
        for k,ids in zip(keys,np.split(order,first[1:])):
            groups[int(k),stage]=ids
    good=sorted(c for c,s in groups if s==0 and (c,2) in groups and (c,4) in groups)
    assert len(good)==44
    folds=np.array_split(sorted(good,key=lambda c:sha256(f"larry-v1-{c}".encode()).digest()),5)
    X={key:source[ids][:,use].mean(0,dtype=float) for key,ids in groups.items()}
    Y={key:np.r_[source[ids][:,readout].mean(0,dtype=float),np.bincount(fate[ids],minlength=5)/len(ids)]
       for key,ids in groups.items()}
    results={}
    details=[]
    arr={}
    for fold,held in enumerate(folds):
        allowed=~np.isin(clone,held)
        rng=np.random.default_rng(208+fold)
        chosen=[rng.choice(i,min(len(i),1000),replace=False) for phase_id in range(5)
                for i in [np.flatnonzero((phase==phase_id)&allowed)]]
        id_=np.concatenate(chosen)
        assert allowed[id_].all()
        ref=fit_reference(source[id_][:,use],phase[id_])
        keys=[k for k in groups if k[0] not in set(held)]
        # Only training target summaries are ever queried.
        T={k:project(source[groups[k]][:,use],ref)[0] for k in keys}
        mu_x=np.array([np.mean([X[k] for k in keys if k[1]==t],axis=0) for t in range(5)])
        mu_y=np.array([np.mean([Y[k] for k in keys if k[1]==t],axis=0) for t in range(5)])
        mu_t=np.array([np.mean([T[k][0] for k in keys if k[1]==t],axis=0) for t in range(5)])
        sx=np.maximum(np.std([X[k]-mu_x[k[1]] for k in keys],axis=0),.05)
        sy=np.maximum(np.std([Y[k]-mu_y[k[1]] for k in keys],axis=0),.05)
        static=(source[id_][:,use]-source[id_][:,use].mean(0))/sx
        C=static.T@static
        C/=np.trace(C)
        q0=np.linalg.eigh(C)[1][:,-DIM:][:,::-1]
        train=[]
        for key in keys:
            a=int(key[1] in (3,4))
            train.append((key,key,a,0))
            if key[1]==0:
                for a in (0,1):
                    for t in (1,2):
                        end=key[0],t+2*a
                        if end in T:
                            train.append((key,end,a,t))
            if key[1] in (1,3):
                end=key[0],key[1]+1
                if end in T:
                    train.append((key,end,a,1))
        dt=np.array([t for _,_,_,t in train])
        arms=np.array([a for _,_,a,_ in train])
        w=np.zeros(len(train))
        for a in (0,1):
            for t in (0,1,2):
                good_row=(arms==a)&(dt==t)
                w[good_row]=1./good_row.sum()/6
        x=np.array([(X[k]-mu_x[k[1]])/sx for k,_,_,_ in train])
        y=np.array([(Y[k]-mu_y[k[1]])/sy for _,k,_,_ in train])
        future=[k for _,k,_,t in train if t>0]
        aux=dict(none=np.stack([T[k][0] for k in future]),
                 progress=np.stack([T[k][0] for k in future]),
                 template=np.stack([mu_t[k[1]] for k in future]),
                 geometry=np.stack([T[k][1] for k in future]))
        test=np.stack([(X[c,0]-mu_x[0])/sx for c in held])
        actual=np.stack([[Y[c,2],Y[c,4]] for c in held])
        n=len(readout)
        arr[f"{fold}_actual"]=actual
        for model,aux_y in aux.items():
            q,r,R,H,loss=fit(q0,x,w,dt,arms,y,aux_y,C,0. if model=="none" else .25)
            z0=test@q
            z1=z0[:,None,:]*np.exp(-np.exp(r))[None]
            z2=z1*np.exp(-np.exp(r))[None]
            np.testing.assert_allclose(z2,z0[:,None,:]*np.exp(-2*np.exp(r))[None],atol=1e-12,rtol=0)
            own=np.stack([finalize(z2[:,a]@R,n,mu_y[2+2*a],sy) for a in (0,1)],axis=1)
            swapped=z0[:,None,:]+np.roll(z1-z0[:,None,:],1,axis=0)
            wrong=np.stack([finalize((swapped[:,a]*np.exp(-np.exp(r[a])))@R,n,mu_y[2+2*a],sy)
                            for a in (0,1)],axis=1)
            results.setdefault(model,[]).append(own)
            results.setdefault(model+"_swap",[]).append(wrong)
            arr.update({f"{fold}_{model}_"+k:v for k,v in
                        dict(q=q,r=r,reader=R,aux_head=H,start=z0,cut=z1,prediction=own).items()})
        mean=np.tile(mu_y[[2,4]][None],(len(held),1,1))
        results.setdefault("stage_mean",[]).append(mean)
        out_direct=[]
        for a in (0,1):
            selection=(arms==a)&(dt==2)
            Z=x[selection]
            beta=Z.T@np.linalg.solve(Z@Z.T+.1*len(Z)*np.eye(len(Z)),y[selection])
            out_direct.append(finalize(test@beta,n,mu_y[2+2*a],sy))
            arr[f"{fold}_direct_{a}_weights"]=beta
        results.setdefault("direct",[]).append(np.stack(out_direct,axis=1))
        details.append(dict(held=[int(c) for c in held],train_clones=len(set(c for c,_ in keys)),
                            terminal_cells=[len(groups[c,p]) for c in held for p in (2,4)],
                            graph_cells=len(id_),graph_neighbors=ref["graph_neighbors"]))
        np.savez_compressed(out/(f"graph{fold}.npz"),**ref)
    truth=np.concatenate([arr[f"{fold}_actual"] for fold in range(5)])
    summary={}
    for name,lists in results.items():
        pred=np.concatenate(lists)
        err=pred-truth
        b=err[:,1]-err[:,0]
        summary[name]=dict(RNA_endpoint=float(np.sqrt(np.mean(err[:,:,:n]**2))),
                           fate_branch=float(np.sqrt(np.mean(b[:,n:]**2))),
                           fate_branch_centered=float(np.sqrt(np.mean((b[:,n:]-b[:,n:].mean(0))**2))),
                           RNA_branch=float(np.sqrt(np.mean(b[:,:n]**2))))
    actual=truth[:,1,n:]-truth[:,0,n:]
    summary["zero_fate_contrast"]={"fate_branch":float(np.sqrt(np.mean(actual**2))),
                                    "fate_branch_centered":float(np.sqrt(np.mean((actual-actual.mean(0))**2)))}
    np.savez_compressed(out/"predictions.npz",**arr,**{"pooled_"+k:np.concatenate(v) for k,v in results.items()})
    (out/"scores.json").write_text(json.dumps(dict(clones=44,folds=details,input_genes=genes[use].tolist(),
       score_genes=genes[readout].tolist(),scores=summary),indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    run(*(Path(x) for x in sys.argv[1:]))
