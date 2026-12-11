"""Test a time-shared interaction residual against identical monotherapy information."""
from collections import defaultdict
from pathlib import Path
import csv, gzip, hashlib, json, re
import numpy as np

HOURS=np.array([0.,3.,6.,9.,12.,24.])
PAIRS=("TM","TW","MW")
LINES=("mcf","lncap")
AXIS=Path("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz")


def read_one(line,symbols):
    f=Path("raw")/(line+".verified.gz")
    data={}
    with gzip.open(f,"rt",newline="") as stream:
        reader=csv.reader(stream)
        header=next(reader)[1:]
        for name,*values in reader:
            if name in symbols:
                assert name not in data
                data[name]=np.array(values,dtype=float)
    labels=[re.fullmatch(r"([A-Z]+)_(\d+)([ABC])",n).groups() for n in header]
    return data,labels


def load():
    symbols=np.load(AXIS)["symbols"].astype(str)
    tables=[read_one(k,set(symbols)) for k in LINES]
    genes=[s for s in symbols if s and all(s in table for table,_ in tables)]
    assert len(genes)==len(set(genes))
    D={}; admission={}
    for line,(table,labs) in zip(LINES,tables):
        x=np.stack([table[s] for s in genes])
        means={}
        for drug in sorted({k[0] for k in labs}):
            times=[]
            for h in HOURS:
                idx=[i for i,(n,t,r) in enumerate(labs) if n==drug and int(t)==h]
                assert len(idx)==3 and len({labs[i][2] for i in idx})==3
                times.append(x[:,idx].mean(1))
            means[drug]=np.stack(times)
        # Treatment and control at hour zero are separately sampled. Anchor the
        # no-exposure effect at zero. At later times subtract a contemporaneous control.
        for k in means:
            if k=="DMSO":continue
            y=means[k]-means["DMSO"]
            y[0]=0
            D[line,k]=y
        admission[line]=dict(samples=len(labs),assayed_genes=len(table),sha256=hashlib.sha256(
            (Path("raw")/(line+".verified.gz")).read_bytes()).hexdigest())
    return D,genes,admission


def inputs(D,key):
    line,pair=key
    u,v=(D[line,k] for k in pair)
    b=u+v
    lower=np.minimum(abs(u),abs(v))
    a=np.sqrt((u*u).mean(1,keepdims=True))
    c=np.sqrt((v*v).mean(1,keepdims=True))
    phi=np.stack([np.sign(b)*lower*(u*v>0),np.sign(b)*lower*(u*v<0),np.tanh(u)*np.tanh(v),
                  u*np.tanh(c)+v*np.tanh(a),lower*np.tanh(b),np.ones_like(b)*np.tanh(a*c)],axis=-1)
    return b,phi


def ridge(blocks,targets,penalty):
    x=np.concatenate(blocks);y=np.concatenate(targets)
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-5)
    a=x/scale
    return np.linalg.solve(a.T@a/len(y)+np.eye(x.shape[1])*penalty,a.T@y/len(y))/scale


def extra(e):
    return np.stack([np.tanh(e),e*np.abs(e)/(1+np.abs(e))],axis=-1)


def history(phi,tau):
    out=[np.zeros_like(phi[0])]
    for i,dt in enumerate(np.diff(HOURS),1):
        d=np.exp(-dt/tau)
        out.append(d*out[-1]+(1-d)*phi[i])
    return out


def direct_feature(phi,base,i,tau,obs=None):
    integrated=history(phi,tau)[i]
    blocks=[phi[i],integrated,history(phi,24.)[i],base[i,:,None],base[max(i-1,0),:,None]]
    if obs is not None:blocks+=[obs[:,None],extra(obs)]
    return np.concatenate(blocks,axis=1)


def fit(method,D,keys,tau,penalty):
    design=[]; target=[]
    for k in keys:
        b,phi=inputs(D,k)
        residual=D[k]-b
        for i,dt in enumerate(np.diff(HOURS),1):
            d=np.exp(-dt/tau)
            if method in ("linear","world"):
                X=phi[i] if method=="linear" else np.c_[phi[i],extra(residual[i-1])]
                design.append((1-d)*X);target.append(residual[i]-d*residual[i-1])
            elif method in ("direct","direct restart"):
                if i!=len(HOURS)-1:continue
                obs=None if method=="direct" else residual[i-1]
                design.append(direct_feature(phi,b,i,tau,obs));target.append(residual[i])
    return ridge(design,target,penalty)


def predict(method,D,key,tau,coef,restart=None):
    b,phi=inputs(D,key)
    if method.startswith("direct"):
        obs=D[key][-2]-b[-2] if method=="direct restart" else None
        return b[-1]+direct_feature(phi,b,len(HOURS)-1,tau,obs)@coef,None
    e=np.zeros_like(b[0]);mid=None
    for i,dt in enumerate(np.diff(HOURS),1):
        if i==len(HOURS)-1:
            mid=e.copy()
            if restart is not None:e=restart
        d=np.exp(-dt/tau)
        X=phi[i] if method=="linear" else np.c_[phi[i],extra(e)]
        e=d*e+(1-d)*(X@coef)
    return b[-1]+e,mid


def neighbor(D,keys,key,k,shrink):
    b,_=inputs(D,key)
    def sig(g):
        base,phi=inputs(D,g)
        z=np.concatenate([base[1:].ravel(),phi[1:,:,[0,1]].ravel()])
        return z/max(np.linalg.norm(z),1e-12)
    own=sig(key)
    nearest=sorted(keys,key=lambda g:-sig(g)@own)[:k]
    return b[-1]+shrink*np.mean([D[g][-1]-inputs(D,g)[0][-1] for g in nearest],axis=0)


def rmse(z):return float(np.sqrt(np.mean(z*z)))


GRID=[(tau,lam) for tau in (3.,12.,36.) for lam in (.03,.3)]
NNGRID=[(k,s) for k in (1,2,4) for s in (.25,.75)]


def choose(method,D,train,axis):
    blocks=sorted({g[axis] for g in train})
    if len(blocks)<2:
        axis=1-axis
        blocks=sorted({g[axis] for g in train})
    grid=NNGRID if method=="neighbor" else GRID
    loss=[]
    for conf in grid:
        val=[]
        for g in blocks:
            fitkeys=[x for x in train if x[axis]!=g]
            tests=[x for x in train if x[axis]==g]
            theta=None if method=="neighbor" else fit(method,D,fitkeys,*conf)
            for t in tests:
                p=neighbor(D,fitkeys,t,*conf) if method=="neighbor" else predict(method,D,t,conf[0],theta)[0]
                val.append(rmse(p-D[t][-1]))
        loss.append(np.mean(val))
    return grid[np.argmin(loss)]


def run():
    D,genes,admission=load()
    keys=[(line,drug) for line in LINES for drug in PAIRS]
    results={};arr={};weights={};focus={}
    for axis,name in ((1,"unseen pair"),(0,"unseen line")):
        scores=defaultdict(dict)
        for held in sorted({k[axis] for k in keys}):
            tr=[k for k in keys if k[axis]!=held]
            te=[k for k in keys if k[axis]==held]
            pars={}; configs={}
            for m in ("world","linear","direct","direct restart","neighbor"):
                configs[m]=choose(m,D,tr,axis)
                if m!="neighbor":
                    pars[m]=fit(m,D,tr,*configs[m])
                    weights[f"{name}/{held}/{m}/coef"]=pars[m]
                weights[f"{name}/{held}/{m}/hyper"]=np.array(configs[m])
            for k in te:
                tag=":".join(k)
                b,phi=inputs(D,k)
                y=D[k][-1]
                p={m:predict(m,D,k,configs[m][0],coef)[0] for m,coef in pars.items()}
                p["neighbor"]=neighbor(D,tr,k,*configs["neighbor"])
                p["sum"]=b[-1]
                p["mean"]=b[-1]*.5
                p["midpoint carry"]=D[k][-2]+b[-1]-b[-2]
                tau,coef=configs["world"][0],pars["world"]
                p["skip"]=predict("world",D,k,tau,coef,restart=np.zeros_like(y))[0]
                p["measured"]=predict("world",D,k,tau,coef,restart=D[k][-2]-b[-2])[0]
                peers=[t for t in te if t!=k]
                swapped=[predict("world",D,k,tau,coef,predict("world",D,t,tau,coef)[1])[0] for t in peers]
                scores["swap"][tag]=np.mean([rmse(z-y) for z in swapped])
                arr[f"{name}/{tag}/swap"]=np.stack(swapped)
                tlin=configs["linear"][0]
                flat=b[-1]+history(phi,tlin)[-1]@pars["linear"]
                assert np.max(abs(flat-p["linear"]))<1e-11
                arr[f"{name}/{tag}/truth"]=y
                for m,z in p.items():
                    arr[f"{name}/{tag}/{m}"]=z;scores[m][tag]=rmse(z-y)
                if name=="unseen pair":
                    focus[k]=p
        results[name]={m:dict(mean=np.mean(list(a.values())),by_condition=a) for m,a in scores.items()}
    key=("lncap","TMW")
    y=D[key][-1]
    base=sum(D["lncap",a][-1] for a in "TMW")
    extra_pair=lambda p:sum((p[k]-inputs(D,k)[0][-1]) for k in keys if k[0]=="lncap")
    triple={"sum":base,"observed doublets":base+extra_pair({k:D[k][-1] for k in keys})}
    for m in ("world","linear","direct","neighbor","skip"):
        triple[m]=base+extra_pair({k:p[m] for k,p in focus.items()})
    results["three drugs"]={m:rmse(p-y) for m,p in triple.items()}
    arr.update({"triple/"+m:p for m,p in triple.items()});arr["triple/truth"]=y
    np.savez_compressed("combination-predictions.npz",**arr)
    np.savez_compressed("combination-weights.npz",genes=genes,hours=HOURS,**weights)
    Path("results.json").write_text(json.dumps(dict(genes=len(genes),admission=admission,scores=results),indent=2))
    print(len(genes),{n:{k:round(v["mean"],5) for k,v in tab.items()} for n,tab in results.items() if n!="three drugs"},results["three drugs"])


if __name__=="__main__":run()
