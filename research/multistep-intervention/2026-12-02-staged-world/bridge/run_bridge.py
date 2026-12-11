"""Carry one frozen RNA codec and the adapted latent transition into each subsequent stage."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"pretrain/code"))
from run import AE, ARMS, fit, standardize, state_fingerprint


def row_z(x):
    return (x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True).clip(min=1e-6)


def indices(source, wanted):
    return [np.flatnonzero(source==g).item() for g in wanted]


def action(fp, dose, hours):
    dose = np.log10(1+np.asarray(dose)).reshape(-1,1)/4
    hours = np.asarray(hours).reshape(-1,1)/72
    return np.column_stack([fp,fp*dose,dose,hours,dose*hours])


def affine(x,y,penalty,prior):
    x0,y0 = x.mean(0),y.mean(0)
    centered=x-x0
    b=np.linalg.solve(centered.T@centered/len(x)+penalty*np.eye(x.shape[1]),
                      centered.T@(y-y0)/len(x)+penalty*prior)
    return x0,y0,b


def rmse(a,b):
    return np.sqrt(np.mean((a-b)**2,axis=-1))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pb=np.load(ROOT/"pretrain/data/pbmc_transfer.npz",allow_pickle=False)
    drug=np.load(ROOT/"drug/panel.npz",allow_pickle=False)
    src=np.load(ROOT.parent/"2026-12-01-partial-observation/intervals/jerber_means.npz",allow_pickle=False)
    genes=drug["genes"]
    train=pb["split"]=="train"
    x,center,scale=standardize(row_z(pb["x"][:,indices(pb["gene"],genes)]),train)
    aux=standardize(pb["a"],train)[0]
    s=row_z(src["mean"][:,:,indices(src["gene"],genes)])
    valid=(src["counts"]>=10).all(1)&np.isfinite(s).all((1,2))
    test=(src["unit"]=="pool1")&valid
    train_hist=(src["unit"]=="pool10")&valid&~np.isin(src["donor"],src["donor"][test])
    assert not set(src["donor"][train_hist])&set(src["donor"][test])
    x0,y=row_z(drug["source"]),row_z(drug["target"])
    names=drug["chemicals"]
    ids=np.array([np.flatnonzero(names==v).item() for v in drug["drug"]])
    labels=drug["labels"]
    a=action(drug["fp"][ids],labels[:,5].astype(float),labels[:,3].astype(float))
    geo=row_z(drug["geo"])
    fp=drug["geo_fp"]
    order=[action(v[None],[dose],[72])[0] for v,dose in
           ((fp[0],2000.),(np.zeros(128),0.),(fp[1],10000.))]
    stats,archive,checkpoint={},{},{}
    for arm in ("random","P02","P07"):
        if arm=="random":
            torch.manual_seed(7)
            codec=AE(64).eval().requires_grad_(False)
        else:
            cfg=next(c for c in ARMS if c[0]==arm)
            codec,_=fit(x[train],aux[train],pb["group"][train],cfg,7,24)
        def encode(v):
            return codec.encode((v-center)/scale).astype(float)
        def decode(v):
            return codec.decode(v).astype(float)*scale+center
        for k,v in codec.state_dict().items():
            checkpoint[arm+"_"+k]=v.numpy()
        sh=encode(s[train_hist].reshape(-1,64)).reshape(-1,3,24)
        z_raw=sh[:,:-1].reshape(-1,24)
        source_sd=z_raw.std(0).clip(min=.03)
        sc=z_raw.mean(0)
        u=(z_raw-sc)/source_sd
        v=(sh[:,1:]-sh[:,:-1]).reshape(-1,24)/source_sd
        _,mean,prior=affine(u,v,.5,np.zeros((24,24)))
        raw=s[test,:-1].reshape(-1,64)
        zs=encode(raw)
        nxt=zs+(((zs-sc)/source_sd)@prior+mean)*source_sd
        s_pred=raw+decode(nxt)-decode(zs)
        archive[arm+"_stage1"]=s_pred
        z0,zt=encode(x0),encode(y)
        stats[arm]=dict(codec=state_fingerprint(codec),stage1=float(rmse(s_pred,s[test,1:].reshape(-1,64)).mean()))
        for inherit in (0,1):
            key=arm+str(inherit)
            well=np.zeros_like(y)
            paths={tag:np.zeros((5,2,2,64)) for tag in ("open","calibrated","restart","direct")}
            for fold in range(5):
                tr=(ids%5!=fold)&(ids%5!=(fold+1)%5)
                te=ids%5==fold
                sz=z0[tr].std(0).clip(min=.03)
                mz=z0[tr].mean(0)
                ma,sa=a[tr].mean(0),a[tr].std(0).clip(min=.1)
                d=np.column_stack([(z0[tr]-mz)/sz,(a[tr]-ma)/sa])
                init=np.zeros((d.shape[1],24))
                init[:24]=inherit*.25*prior
                dm,bias,w=affine(d,(zt[tr]-z0[tr])/sz,.5,init)
                def parts(z,act):
                    drift=(bias+((z-mz)/sz-dm[:24])@w[:24])*sz
                    res=(((act-ma)/sa-dm[24:])@w[24:])*sz
                    return drift,res
                def step(z,act,gains):
                    drift,res=parts(z,act)
                    return z+gains[0]*drift+gains[1]*res
                new=step(z0[te],a[te],(1,1))
                well[te]=x0[te]+decode(new)-decode(z0[te])
                for param,values in dict(dm=dm,bias=bias,w=w,sz=sz,mz=mz,ma=ma,sa=sa).items():
                    checkpoint[key+f"_fold{fold}_"+param]=values
                for number in (0,1):
                    other=1-number
                    zc,zm=encode(geo[other,:2])
                    zend=encode(geo[other,2:4])
                    def gains(direct):
                        dx,dy=[],[]
                        for edge in range(3):
                            start,goal,act=(zc,zm,order[0]) if edge==0 else (zm,zend[edge-1],order[edge])
                            if direct and edge:
                                u,v=parts(zc,order[0])
                                u2,v2=parts(zc,act)
                                cols=(u+u2,v+v2);start=zc
                            else:
                                cols=parts(start,act)
                            dx.append(np.column_stack(cols)/sz[:,None]);dy.append((goal-start)/sz)
                        X,Y=np.vstack(dx),np.concatenate(dy)
                        return np.linalg.solve(X.T@X+.1*np.eye(2),X.T@Y)
                    g=gains(False)
                    gd=gains(True)
                    anchor,mid=encode(geo[number,:2])
                    for branch in (0,1):
                        end=order[branch+1]
                        for tag in paths:
                            cuts=(1.,1.) if tag=="open" else g
                            if tag=="restart":
                                origin,baseline=mid,geo[number,1]
                                future=step(mid,end,cuts)
                            else:
                                origin,baseline=anchor,geo[number,0]
                                if tag=="direct":
                                    future=step(anchor,order[0],gd)+step(anchor,end,gd)-anchor
                                else:
                                    future=step(step(anchor,order[0],cuts),end,cuts)
                            paths[tag][fold,number,branch]=baseline+decode(future[None])[0]-decode(origin[None])[0]
            archive[key+"_wells"]=well
            perf={}
            for name,pred in paths.items():
                archive[key+"_"+name]=pred
                perf[name]=dict(arms=rmse(pred,geo[None,:,2:4]).mean((0,1)).tolist(),
                    contrast=float(rmse(pred[:,:,1]-pred[:,:,0],geo[None,:,3]-geo[None,:,2]).mean()))
            stats[arm][str(inherit)]=dict(whole_drug=float(np.mean([rmse(well[ids==i],y[ids==i]).mean() for i in range(len(names))])),seq=perf)
    archive.update(y=y,ids=ids,stage1_truth=s[test,1:].reshape(-1,64),sequence_truth=geo[:,2:4])
    np.savez_compressed(HERE/"predictions.npz",**archive)
    checkpoint.update(center=center,scale=scale,genes=genes)
    np.savez_compressed(HERE/"codec-and-slopes.npz",**checkpoint)
    out=dict(train_histories=int(train_hist.sum()),test_histories=int(test.sum()),pbmc_train=int(train.sum()),stats=stats,
             protocol_sha256=hashlib.sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest())
    (HERE/"scores.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
