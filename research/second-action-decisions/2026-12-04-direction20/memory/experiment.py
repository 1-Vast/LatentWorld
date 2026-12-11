"""Cross-fitted, outcome-ranked innovation readout on clone/culture-isolated RNA."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


DATA = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data")
ALPHAS = (.03,.3,3.)
RANKS = (1,4,12)
KINDS = ("linear","rbf")


def weights(groups):
    _,inverse,count = np.unique(groups,return_inverse=True,return_counts=True)
    w = 1/count[inverse]
    return w/w.sum()


class Regressor:
    def __init__(self,x,y,w,a,kind):
        self.center = w@x
        self.scale = max(np.sqrt(w@np.sum((x-self.center)**2,axis=1)),1e-6)
        self.z = (x-self.center)/self.scale
        self.kind = kind
        self.my = w@y
        k = self.kernel(self.z)
        self.coef = np.linalg.solve(k+np.diag(a/(len(w)*w)),y-self.my)

    def kernel(self,q):
        g = q@self.z.T
        if self.kind=="linear":
            return g
        return np.exp(-.5*np.maximum((q*q).sum(1)[:,None]+(self.z*self.z).sum(1)-2*g,0))

    def __call__(self,x):
        return self.my+self.kernel((x-self.center)/self.scale)@self.coef


def anchored_ridge(x,y,w,a):
    weighted = x*np.sqrt(w[:,None])
    gram = weighted@weighted.T
    reg = a*np.trace(gram)/max(len(x),1)+1e-9
    return weighted.T@np.linalg.solve(gram+reg*np.eye(len(x)),y*np.sqrt(w[:,None]))


def measure(pred,truth,groups):
    return {str(g):float(np.sqrt(np.mean((pred[groups==g]-truth[groups==g])**2))) for g in np.unique(groups)}


def average(score):
    return float(np.mean(list(score.values())))


def leading(x):
    values,vectors=np.linalg.eigh((x+x.T)/2)
    return values[::-1],vectors[:,::-1]


class Study:
    def __init__(self,data,alpha,kind):
        self.x,self.m,self.y = data["full"].astype(float).transpose(1,0,2)
        self.g,self.d = data["culture"],data["donor"]
        self.a,self.kind=alpha,kind
        self.heads,self.readouts={},{}

    def parts(self,index):
        for group in np.unique(self.g[index]):
            local = np.flatnonzero(self.g[index]==group)
            val = index[local]
            fit = index[(self.g[index]!=group)&~np.isin(self.d[index],self.d[val])]
            if not len(fit):
                raise ValueError("no training cultures for an honest inner readout")
            yield fit,val,local

    def head(self,tr):
        key=tuple(tr)
        if key not in self.heads:
            x,m,y=self.x[tr],self.m[tr],self.y[tr]
            self.heads[key]=Regressor(x,np.column_stack((y-x,m-x,y)),weights(self.g[tr]),self.a,self.kind)
        return self.heads[key]

    def raw(self,tr,q):
        end_shift,mid_shift,end=np.split(self.head(tr)(self.x[q]),3,axis=1)
        return self.x[q]+end_shift,mid_shift,end

    def readout(self,tr):
        key=tuple(tr)
        if key not in self.readouts:
            w=weights(self.g[tr])
            measured=self.m[tr]-self.x[tr]
            common=w@measured
            b,h=np.zeros_like(measured),np.zeros_like(measured)
            for fit,val,local in self.parts(tr):
                b[local],h[local],_=self.raw(fit,val)
            # Measured and out-of-culture predicted innovations have the same
            # origin reference. The second-stage loss reads both during fitting.
            side=np.row_stack((measured-common,h-common))
            residual=np.tile(self.y[tr]-b,(2,1))
            matrix=anchored_ridge(side,residual,np.tile(.5*w,2),self.a)
            self.readouts[key]=(matrix,common,h)
        return self.readouts[key]

    def channels(self,tr,q):
        b,h,end=self.raw(tr,q)
        matrix,common,_=self.readout(tr)
        delta=self.m[q]-self.x[q]-common
        return b,(h-common)@matrix,delta@matrix,end,h

    def prepare(self,tr,seed):
        s,e,real=[np.zeros_like(self.y[tr]) for _ in range(3)]
        for fit,val,local in self.parts(tr):
            b,s[local],real[local],_,_=self.channels(fit,val)
            e[local]=self.y[val]-b
        matrix,common,pred_mid_oof=self.readout(tr)
        _,sing,vt=np.linalg.svd(matrix,full_matrices=False)
        visible=vt[sing>max(1e-10,1e-8*sing.max())].T
        w=weights(self.g[tr])
        u=s@visible
        v=e@visible
        k=(u*w[:,None]).T@v
        cov=(u*w[:,None]).T@u
        values,orth=leading(k+k.T-cov)
        axes=visible@orth
        per_source=[]
        for group in np.unique(self.g[tr]):
            ok=self.g[tr]==group
            score=s[ok]@axes
            per_source.append((2*score*(e[ok]@axes)-score**2).mean(0))
        greedy=np.min(per_source,axis=0)>1e-12
        tolerance=1e-12
        pooled=values>tolerance
        rr=anchored_ridge(s,e,w,self.a)
        _,rr_basis=leading((e*w[:,None]).T@(s@rr))
        _,pca=leading(cov)
        t=real@visible
        _,measured_pca=leading((t*w[:,None]).T@t)
        noise=np.random.default_rng(seed).normal(size=(visible.shape[1],visible.shape[1]))
        random=np.linalg.qr(noise)[0]
        basis={"risk":axes[:,pooled],"robust":axes[:,pooled&greedy],"predictable":visible@pca,
               "measured_var":visible@measured_pca,"sensitive":visible,"random":visible@random,"rrr":rr_basis}
        # Build two-step and privileged-information direct comparators on the same training observations.
        second=Regressor(self.m[tr],self.y[tr]-self.m[tr],w,self.a,self.kind)
        privileged=Regressor(np.column_stack((self.x[tr],self.x[tr]+pred_mid_oof)),
                             self.y[tr]-self.x[tr],w,self.a,self.kind)
        check=[]
        for j in (1,4,12):
            z=basis["risk"][:,:j]
            corr=(s@z)@z.T
            empirical=w@np.sum(e*e-(e-corr)**2,axis=1)
            check.append(abs(empirical-values[pooled][:j].sum()))
        return dict(basis=basis,rr=rr,head=self.head(tr),matrix=matrix,common=common,second=second,priv=privileged,
                    values=values,visible_rank=visible.shape[1],identity_error=max(check),train_oof_s=s,
                    train_oof_e=e,train_groups=self.g[tr],source_gains=np.asarray(per_source))


def predict(fit,x):
    d,m,raw=np.split(fit["head"](x),3,axis=1)
    b=x+d
    mid=x+m
    return b,(m-fit["common"])@fit["matrix"],{
        "zero":b,"direct_raw":raw,"ordinary_steps":mid+fit["second"](mid),
        "privileged_direct":x+fit["priv"](np.column_stack((x,mid)))}


def correction(fit,name,rank):
    z=fit["basis"][name][:,:rank]
    return (fit["rr"]@z if name=="rrr" else z)@z.T


def variants(fit,x):
    b,s,simple=predict(fit,x)
    for name,y in simple.items():
        yield name,0,y
    yield "full",0,b+s
    for name in fit["basis"]:
        for r in RANKS:
            yield name,r,b+s@correction(fit,name,r)


def process(data,study,out):
    g,don,y=data["culture"],data["donor"],data["full"][:,2]
    all_scores,folds={},[]
    for fold in range(5):
        tr,va,te=[data[f"{key}_{fold}"] for key in ("train","val","test")]
        for group in (g,don):
            assert all(set(group[a]).isdisjoint(group[b]) for a,b in ((tr,va),(tr,te),(va,te)))
        selected,models={},{}
        for a in ALPHAS:
            for kind in KINDS:
                model=Study(data,a,kind)
                fit=model.prepare(tr,701+fold)
                models[a,kind]=fit
                for name,r,p in variants(fit,data["full"][va,0]):
                    groups=[name]
                    if name in ("direct_raw","privileged_direct","zero"):
                        groups+=["strong_direct"]
                    score=average(measure(p,y[va],g[va]))
                    for family in groups:
                        if family not in selected or score<selected[family][0]:
                            selected[family]=(score,name,r,a,kind)
        predictions={}
        aux={}
        for family,(_,name,r,a,kind) in selected.items():
            fit=models[a,kind]
            x=data["full"][te,0].astype(float)
            b,s,simple=predict(fit,x)
            if name in simple:
                pred=simple[name]
            elif name=="full":
                pred=b+s
            else:
                proj=correction(fit,name,r)
                pred=b+s@proj
            predictions[family]=pred
            if family not in ("risk","robust"):
                continue
            # Locked-config comparisons, matched swap errors aggregated over all other
            # donors in each culture. Base stays with the recipient in every query.
            measured=(data["full"][te,1]-x-fit["common"])@fit["matrix"]
            for label,v in (("zero",b),("full",b+s),("measured",b+measured@proj),
                            ("same_rank_rrr",b+s@correction(fit,"rrr",r))):
                predictions[family+"_"+label]=v
            other,other_real=[],[]
            for i in range(len(te)):
                peers=(g[te]==g[te[i]])&(don[te]!=don[te[i]])
                if not peers.any():
                    raise ValueError("no matched peer for swap")
                other.append(np.mean((b[i]+s[peers]@proj-y[te[i]])**2))
                other_real.append(np.mean((b[i]+measured[peers]@proj-y[te[i]])**2))
            aux[family]=dict(selected_rank=min(r,fit["basis"][name].shape[1]),visible_rank=fit["visible_rank"],
                             swaps=np.asarray(other),measured_swaps=np.asarray(other_real),
                             b=b,s=s,measured=measured,proj=proj)
        fold_metrics={}
        for n,v in predictions.items():
            scores=measure(v,y[te],g[te])
            all_scores.setdefault(n,{}).update(scores)
        for n,info in aux.items():
            for method in ("swaps","measured_swaps"):
                scores={str(c):float(np.sqrt(info[method][g[te]==c].mean())) for c in np.unique(g[te])}
                all_scores.setdefault(n+"_"+method,{}).update(scores)
            fold_metrics[n]=[info["selected_rank"],info["visible_rank"]]
        arrays={n+"_"+k:v for n,info in aux.items() for k,v in info.items() if isinstance(v,np.ndarray)}
        np.savez_compressed(out/f"{study}-{fold}.npz",**predictions,**{"aux_"+k:v for k,v in arrays.items()},
                            train=tr,validation=va,test=te,truth=y[te],donor=don[te],culture=g[te])
        with (out/f"{study}-{fold}-weights.pkl").open("wb") as f:
            pickle.dump((models,selected),f)
        folds.append({"selected":selected,"ranks":fold_metrics,
                      "identity_max":max(f["identity_error"] for f in models.values())})
    return {"groups":all_scores,"scores":{n:average(v) for n,v in all_scores.items()},"folds":folds,
            "source_sha256":hashlib.sha256((DATA/(study+".npz")).read_bytes()).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for study in ("cuomo","jerber"):
        data=dict(np.load(DATA/(study+".npz")))
        result=process(data,study,args.out)
        (args.out/(study+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
        print(study,result["scores"],flush=True)
