"""Compare observable-direction interventions at the output of an actual latent RNA step."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import load_npz

DONORS = ("13176","27678","31800","32606")
ROOT = Path("/root/autodl-tmp/lcw_paired_tau_pilot/pretrain/GSE305370")
PANEL = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data/cuomo.npz")


def load():
    requested = list(np.load(PANEL)["genes"])
    common = set(requested)
    for d in DONORS:
        for day in (2,3,7):
            common &= set(np.load(ROOT/f"{d}-{day}-meta.npz")["gene"])
    genes = np.array([g for g in requested if g in common])
    cells, atac, availability = [],[],[]
    for d in DONORS:
        seq=[]
        for day in (2,3,7):
            prefix=str(ROOT/f"{d}-{day}")
            meta=np.load(prefix+"-meta.npz"); order={g:i for i,g in enumerate(meta["gene"])}
            r=load_npz(prefix+"-rna.npz")[:,[order[g] for g in genes]].toarray().astype(float)
            assert len(np.unique(meta["barcode"]))==len(r)==192
            seq.append(r)
            if day==2:
                order={g:i for i,g in enumerate(meta["atac_gene"])}
                ix=[order[g] for g in genes]
                va=load_npz(prefix+"-atac.npz")[:,ix].toarray().astype(float)
                assert va.shape==r.shape
                atac.append(va);availability.append(meta["atac_feature_present"][ix])
        cells.append(seq)
    return np.array(cells),np.array(atac),np.all(availability,axis=0),genes


def cosine(x,y):
    return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-15))


def ridge(blocks,y,tr,query,lam=1.,kernel="linear"):
    train,evals=[],[]
    for v,u in zip(blocks,query):
        mu=v[tr].mean(0)
        scale=np.sqrt(np.mean(np.sum((v[tr]-mu)**2,axis=1)))+.0001
        train.append((v[tr]-mu)/scale);evals.append((u-mu)/scale)
    x=np.concatenate(train,axis=1);q=np.concatenate(evals,axis=1)
    def gram(a,b):
        if kernel=="linear": return a@b.T
        distances=(a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T
        return np.exp(-np.maximum(distances,0)/2)
    mu=y[tr].mean(0)
    return mu+gram(q,x)@np.linalg.solve(gram(x,x)+lam*np.eye(len(tr)),y[tr]-mu)


def teacher(cells,atac,present,tr):
    x=cells[:,0].mean(1);a=atac.mean(1)
    # Gene-wise cross-sectional RNA conditional means given accessibility at the start.
    xa=cells[tr,0].reshape(-1,x.shape[1]); aa=atac[tr].reshape(-1,x.shape[1])
    xa-=xa.mean(0);aa-=aa.mean(0)
    denom=np.mean(aa**2,axis=0)
    slope=np.maximum(np.mean(xa*aa,axis=0),0)/(denom+.03)
    slope[~present]=0
    proxy=(a-a[tr].mean(0))*slope-(x-x[tr].mean(0))
    delta=cells[:,1].mean(1)-x
    mean=delta[tr].mean(0)
    resid=delta[tr]-mean
    beta=np.clip((resid[:,present]*proxy[tr][:,present]).sum()/
                 ((proxy[tr][:,present]**2).sum()+1e-7),0,2)
    q=mean+beta*proxy
    q_absent=mean-beta*(x-x[tr].mean(0))
    scale=np.sqrt((delta[tr]**2).mean(0))+.04
    reliability=(np.abs(mean)+np.std(beta*proxy[tr],axis=0))/scale
    order=np.argsort(-np.where(present,reliability,-np.inf),kind="stable")[:min(24,int(present.sum()))]
    return q,q_absent,mean,order,slope,float(beta)


def adjust(h, j, q, method):
    """j is the measured-gene decoder Jacobian. h lives in the orthonormal RNA chart."""
    if np.linalg.norm(q)<1e-12 or len(q)==0: return h.copy()
    unit=q/np.linalg.norm(q)
    if method=="ray":
        c=j-np.outer(unit,unit@j)
        a=np.eye(len(h))+c.T@c/(np.linalg.norm(j,2)**2+1e-12)
        est=np.linalg.solve(a,h); v=j.T@unit
        if v@est<0:
            normal=np.linalg.solve(a,v)
            est-=normal*(v@est)/(v@normal+1e-15)
        return est
    row_norm=np.linalg.norm(j,axis=1)
    normals=np.sign(q)[:,None]*j/np.maximum(row_norm[:,None],1e-10)
    weights=np.abs(q)/np.maximum(np.mean(np.abs(q)),1e-12)
    # Divide by observed dimension then multiply by d, making lambda=1 comparable across charts.
    weights *= len(h)/len(q)
    def objective(u):
        conflict=np.minimum(normals@u,0)
        return .5*np.sum((u-h)**2)+.5*weights@(conflict**2), u-h+normals.T@(weights*conflict)
    result=minimize(objective,h,jac=True,method="BFGS",options={"gtol":1e-9,"maxiter":120})
    if np.linalg.norm(result.jac)>3e-7: raise RuntimeError(result.message)
    return result.x


def select_direct(x,a,end,other,tr,query):
    # Select direct endpoint ridge, or direct with an auxiliary forecast of the measured midpoint.
    def predict(rows,ids,params):
        lam,kind,keep,aux=params
        blocks=[x,a]; q=[x[ids],a[ids]]
        if aux:
            mid_model=lambda ix: ridge(blocks,other,rows,[x[ix],a[ix]],lam,kind)
            blocks=blocks+[mid_model(np.arange(len(x)))]
            q=q+[blocks[-1][ids]]
        return ridge(blocks,end-keep*x,rows,q,lam,kind)+keep*x[ids]
    choices=[(v,k,keep,aux) for v in (.1,1,10) for k in ("linear","rbf")
             for keep in (0,1) for aux in (False,True)]
    def error(choice):
        return np.mean([np.mean((predict(tr[tr!=i],[i],choice)[0]-end[i])**2) for i in tr])
    chosen=min(choices,key=error)
    return predict(tr,query,chosen),chosen


def run(data,dst,permutation_seeds=(13,29,47,71,103)):
    cells,atac,present,genes=data;n=len(cells);x=cells.mean(2);a=atac.mean(1)
    saved={}; diagnostics=[]
    for i in range(n):
        tr=np.flatnonzero(np.arange(n)!=i)
        training=cells[tr].reshape(-1,x.shape[-1])
        basis=np.linalg.svd(training-training.mean(0),full_matrices=False)[2][:8].T
        y0=x[:,0];dm=x[:,1]-y0;de=x[:,2]-x[:,1];q,absent,common,order,slope,beta=teacher(cells,atac,present,tr)
        j=basis[order]
        full=ridge([y0,a],dm,tr,[y0,a]); h=full@basis
        u=h[i]; qi=q[i,order]
        f=lambda y: ridge([x[:,1]],de,tr,[y.reshape(-1,len(genes))])@basis@basis.T
        def finish(v):
            return v+f(v)[0]
        def save(name,mid,end):
            if name not in saved: saved[name]=np.zeros((n,2,len(genes)))
            saved[name][i]=np.stack((mid,end))
        def advance(name,v):
            mid=y0[i]+basis@v; save(name,mid,finish(mid))
        ordinary=adjust(u,j,qi,"cone")
        advanced={"open":u,"ray":adjust(u,j,qi,"ray"),"cone":ordinary,
                  "cone_common":adjust(u,j,common[order],"cone"),
                  "cone_no_atac":adjust(u,j,absent[i,order],"cone"),
                  "reverse":adjust(u,j,-qi,"cone"),
                  "shrink":u*(np.linalg.norm(ordinary)/(np.linalg.norm(u)+1e-15))}
        for seed in permutation_seeds:
            advanced[f"perm_{seed}"]=adjust(u,j,np.random.default_rng(seed).permutation(qi),"cone")
        # Bilinear multi-output distillation, equal weights for true and guided target displacement.
        # This auxiliary-loss comparator targets the same partially observed genes and same proxy.
        yn=dm.copy()
        for k in tr:
            tq=q[k,order]
            magnitude=np.linalg.norm(dm[k,order])
            if np.linalg.norm(tq)>1e-12:
                yn[k,order]=.5*(dm[k,order]+tq*magnitude/np.linalg.norm(tq))
        advanced["auxiliary"]=ridge([y0,a],yn,tr,[y0[[i]],a[[i]]])[0]@basis
        advanced["concat"]=ridge([y0,a,q],dm,tr,[y0[[i]],a[[i]],q[[i]]])[0]@basis
        advanced["rna_only"]=ridge([y0],dm,tr,[y0[[i]]])[0]@basis
        for name,v in advanced.items():
            advance(name,v)
        zero=dm[tr].mean(0)@basis
        advance("skip_specific",zero)
        alt=[adjust(h[k],j,q[k,order],"cone") for k in tr]
        advance("swap_update",np.mean(alt,axis=0))
        save("measured_restart",x[i,1],finish(x[i,1]))
        direct, chosen=select_direct(y0,a,x[:,2],x[:,1],tr,[i])
        directm,_=select_direct(y0,a,x[:,1],x[:,2],tr,[i])
        save("direct",directm[0],direct[0])
        save("common",x[tr,1].mean(0),x[tr,2].mean(0))
        true=dm[i,order]; base_measured=j@u; proj=j@np.linalg.pinv(j)@qi
        _,sing,_=np.linalg.svd(j,full_matrices=False)
        norms={k:float(np.linalg.norm(v)) for k,v in advanced.items()}
        diagnostics.append(dict(fold=i,genes=genes[order].tolist(),rank=int(np.linalg.matrix_rank(j)),
                    singular=sing.tolist(),relative_proxy_accessible=float(np.linalg.norm(proj)/(np.linalg.norm(qi)+1e-15)),
                    proxy_delta_cosine=cosine(qi,true),common_delta_cosine=cosine(common[order],true),
                    observed_sign=float((np.sign(qi)==np.sign(true)).mean()),baseline_direction_cos=cosine(qi,base_measured),
                    projected_direction_cos=cosine(qi,j@ordinary),proxy_atac_displacement_rms=float(np.sqrt(np.mean((q[i]-absent[i])**2))),
                    retention=beta,case_direct=chosen,cone_change=float(np.linalg.norm(ordinary-u)),norms=norms))
        np.savez_compressed(dst/f"weights-{i}.npz",basis=basis,order=order,slope=slope,beta=beta,
                        train=tr,train_rna=x[tr],train_atac=a[tr],train_proxy=q[tr],stage_mean=common)
    truth=x[:,1:3];scores={}
    for name,pred in saved.items():
        by=np.sqrt(np.mean((pred-truth)**2,axis=-1))
        scores[name]={"24h_per_donor":by[:,0].tolist(),"120h_per_donor":by[:,1].tolist(),
                     "24h":float(by[:,0].mean()),"120h":float(by[:,1].mean())}
    np.savez_compressed(dst/"pred.npz",**saved,truth=truth,genes=genes,donors=DONORS)
    report=dict(scores=scores,folds=diagnostics,genes=len(genes),atac_measured=int(present.sum()),donors=DONORS)
    (dst/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    dst=Path(sys.argv[1]);dst.mkdir(exist_ok=True)
    run(load(),dst)
