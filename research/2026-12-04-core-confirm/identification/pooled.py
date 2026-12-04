"""Predict tracked donors' RNA using only an anonymous, physically pooled intermediate mean."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.spatial.distance import cdist


DATA = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data")
REG = (.003, .03, .3, 3., 30.)
CONFIG = [(k,a) for k in ("linear","radial") for a in REG]
TRANS = [(.03,.25),(.03,1.),(.3,.25),(.3,1.),(3.,1.)]


class Smooth:
    def __init__(self, x, y, weights, config):
        self.w = weights / weights.sum()
        self.mu, self.base = self.w@x, self.w@y
        scale = np.sqrt(self.w @ (x-self.mu)**2)
        self.unit = np.maximum(scale,.035)*np.sqrt(x.shape[1])
        self.x = (x-self.mu)/self.unit
        self.kernel, alpha=config
        dd=cdist(self.x,self.x,"sqeuclidean")
        self.width=max(1.e-9,float(np.median(dd)))
        k=self.gram(self.x)
        self.mean=self.w@k
        k=k-self.mean[:,None]-self.mean[None,:]+self.mean@self.w
        ridge=alpha*max(1.e-8,float(self.w@k.diagonal()))
        self.dual=np.linalg.solve(k+np.diag(ridge/(len(x)*self.w)), y-self.base)

    def gram(self,z):
        if self.kernel=="linear":
            return z@self.x.T
        return np.exp(-cdist(z,self.x,"sqeuclidean")/self.width)

    def __call__(self,x):
        k=self.gram((x-self.mu)/self.unit)
        return self.base+(k-self.mean[None,:]-(k@self.w)[:,None]+self.mean@self.w)@self.dual


def design(d, ids):
    full=d["full"][ids]
    group,g,ng=np.unique(d["culture"][ids],return_inverse=True,return_counts=True)
    # Only pooling routine consumes the intermediate donor IDs. Forecast receives a group mean.
    one=np.eye(len(group))[g].T
    avg=one/ng[:,None]
    total=one * d["counts"][ids,1][None,:]
    total/=total.sum(1,keepdims=True)
    x,m,y=full.transpose(1,0,2)
    return dict(x=x,oracle_m=m,y=y,g=g,group=group,ids=ids,avg=avg,wx=1/ng[g],
                cx=avg@x,cm=total@m,cy=avg@y,dx=x-(avg@x)[g],
                dy=y-(avg@y)[g],dm=m-(avg@m)[g])


def rmse(bundle,p):
    return np.sqrt(bundle["avg"]@np.mean((p-bundle["y"])**2,axis=1))


def features(b,mode):
    g=b["g"]
    if mode=="start":return b["x"]
    if mode=="pool":return np.column_stack((b["x"],b["cx"][g],b["cm"][g]))
    if mode=="centered":return np.column_stack((b["dx"],b["cx"][g],b["cm"][g]))
    if mode=="labeled":return np.column_stack((b["x"],b["oracle_m"],b["cx"][g],b["cm"][g]))
    if mode=="pooled_only":return b["cm"][g]
    if mode=="between":return np.column_stack((b["cx"],b["cm"]))
    if mode=="no_measure":return b["cx"]
    raise KeyError(mode)


def predict(tr,va,te):
    outputs={}; weights={}
    def select(name, opts):
        best=min(range(len(opts)), key=lambda i:rmse(va,opts[i][0]).mean())
        outputs[name]=opts[best][1]
        weights[name]=best
        return opts[best]
    def models(x,y,w,evalx):
        return [tuple(f(z) for z in evalx) for c in CONFIG for f in [Smooth(x,y,w,c)]]
    ref=tr["cy"].mean(0)
    outputs["common"]=np.broadcast_to(ref,te["y"].shape)
    for mode in ("start","pool","centered","labeled","pooled_only"):
        opts=models(features(tr,mode),tr["y"],tr["wx"],[features(b,mode) for b in (va,te)])
        select(mode,opts)
    within=models(tr["dx"],tr["dy"],tr["wx"],[va["dx"],te["dx"]])
    within=[tuple(a-(b["avg"]@a)[b["g"]] for a,b in zip(pair,(va,te))) for pair in within]
    # Select within-component estimator solely by within-source error on development pools.
    idx=min(range(len(within)),key=lambda j:np.sqrt(va["avg"]@np.mean((within[j][0]-va["dy"])**2,axis=1)).mean())
    wv,wt=within[idx]
    weights["within"]=idx
    betweenx=features(tr,"between")
    def build(own,other,prior,mode="between"):
        z=features(tr,mode)
        return [(f(features(va,mode))[va["g"]]+wv+own[va["g"]],
                 f(features(te,mode))[te["g"]]+wt+other[te["g"]])
                for c in CONFIG for f in [Smooth(z,tr["cy"]-prior,np.ones(len(z)),c)]]
    zero=[np.zeros_like(b["cy"]) for b in (tr,va,te)]
    ordinary=build(zero[1],zero[2],zero[0])
    select("separate",ordinary)
    select("no_measure",build(zero[1],zero[2],zero[0],"no_measure"))
    full=[]
    pure=[]
    for penalty,strength in TRANS:
        prior=Smooth(tr["dm"],tr["dy"],tr["wx"],("linear",penalty))
        mid0=tr["cm"].mean(0)
        partial=[strength*prior(b["cm"]-mid0) for b in (tr,va,te)]
        full.extend(build(partial[1],partial[2],partial[0]))
        off=np.mean(tr["cy"]-partial[0],axis=0)
        pure.append(tuple(w+(off+t)[b["g"]] for w,t,b in zip((wv,wt),partial[1:],(va,te))))
    select("shared",full)
    select("only_within_transfer",pure)
    # Equal family-search allowance for the strongest raw/direct model: five input scalings.
    controls=[]
    for factor in (.125,.5,1.,2.,8.):
        def scaled(b):
            # Scaling after training standardization: duplicate intermediate blocks with a gate in kernel space.
            return (b["dx"],b["cx"][b["g"]],b["cm"][b["g"]])
        arrays=[scaled(b) for b in (tr,va,te)]
        # Standardize group/individual blocks using training rows; the fixed scaling is carried by the Gram.
        w=tr["wx"]/tr["wx"].sum()
        centers=[w@a for a in arrays[0]]
        scales=[np.maximum(np.sqrt(w@(a-mu)**2),.035) for a,mu in zip(arrays[0],centers)]
        z=[np.column_stack([(a-mu)/sd*s for a,mu,sd,s in zip(sets,centers,scales,(1.,1.,factor))])/np.sqrt(128*(2+factor**2)) for sets in arrays]
        gram=z[0]@z[0].T
        width=max(np.median(cdist(z[0],z[0],"sqeuclidean")),1.e-8)
        for kernel,alpha in CONFIG:
            def get(v):
                return v@z[0].T if kernel=="linear" else np.exp(-cdist(v,z[0],"sqeuclidean")/width)
            k=get(z[0]);base=w@tr["y"];mean=w@k
            kc=k-mean[:,None]-mean[None,:]+mean@w
            dual=np.linalg.solve(kc+np.diag(max(w@kc.diagonal(),1.e-8)*alpha/(len(w)*w)),tr["y"]-base)
            pair=[]
            for zi in z[1:]:
                ki=get(zi)
                pair.append(base+(ki-mean-(ki@w)[:,None]+mean@w)@dual)
            controls.append(pair)
    select("block_direct",controls)
    return outputs,weights


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    report={}
    for study in ("cuomo","jerber"):
        data=np.load(DATA/(study+".npz"))
        stats={}; choices=[]
        for f in range(5):
            ix=[data[f"{k}_{f}"] for k in ("train","val","test")]
            tr,va,te=[design(data,i) for i in ix]
            assert all(not np.isin(data[k][ix[2]],data[k][np.concatenate(ix[:2])]).any() for k in ("donor","culture"))
            preds,sel=predict(tr,va,te)
            sw=dict(te,cm=np.roll(te["cm"],1,axis=0))
            shuffled,alt=predict(tr,va,sw)
            assert sel==alt
            preds["wrong_pool"]=shuffled["shared"]
            np.savez_compressed(out/f"{study}-{f}.npz",rows=te["ids"],**preds)
            choices.append(sel)
            for k,p in preds.items():
                stats.setdefault(k,{}).update(dict(zip(te["group"],rmse(te,p))))
        report[study]=dict(rmse={k:float(np.mean(list(t.values()))) for k,t in stats.items()},
                           per_pool=stats,choices=choices)
        print(study,report[study]["rmse"],flush=True)
    (out.parent/(out.name+"-scores.json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("out",type=Path);main(ap.parse_args().out)
