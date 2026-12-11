"""Audit a genuine state x prospective input x horizon interaction on ERK trajectories."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def state(y):
    return np.column_stack((y[:,-1],y[:,-1]-y[:,-5],y[:,-4:].mean(1)-y[:,:-4].mean(1)))


def inputs(f):
    h=np.arange(1,f.shape[1]+1,dtype=float)
    impulses=f[0]
    return np.column_stack((impulses,np.cumsum(impulses),np.convolve(impulses,.8**np.arange(len(h)))[:len(h)]))


def run(old,paths,out):
    panels=old.load_panels(paths)
    base=old.train(panels,penalty=.1)
    train=[(key,p) for key,p in panels.items() if key[1]<=3 and key[2]==1]
    def batches(sub):
        for (width,rep,view),p in sub:
            for t in old.windows(p,width):
                y,past,f=old.context(p,t,10)
                yield y,past,f,p[0][:,t:t+10]
    raw=np.concatenate([state(y) for y,_,_,_ in batches(train)])
    center,scale=raw.mean(0),np.maximum(raw.std(0),1e-6)
    h=np.arange(1,11)/10.
    time=np.column_stack((np.ones(10),h,h*h))
    def phi(y,f):
        return np.einsum("bi,hj,hk->bhijk",(state(y)-center)/scale,inputs(f),time).reshape(len(y),10,27)
    gram=np.zeros((27,27)); rhs=np.zeros(27); n=0
    for y,past,f,truth in batches(train):
        a=phi(y,f).reshape(-1,27)
        residual=truth-old.predict(base,"direct",y,past,f)
        gram+=a.T@a; rhs+=a.T@residual.ravel(); n+=len(a)
    dense=np.linalg.solve(gram+np.diag(.1*np.maximum(gram.diagonal(),.001*n)),rhs).reshape(3,3,3)
    def projected(tensor,bases):
        ps=[u@u.T for u in bases]
        return np.einsum("ia,jb,kc,abc->ijk",*ps,tensor)
    modes=[np.linalg.svd(np.moveaxis(dense,k,0).reshape(3,-1),full_matrices=False)[0][:,:2] for k in range(3)]
    rng=np.random.default_rng(41)
    random=[np.linalg.qr(rng.normal(size=(3,2)))[0] for _ in range(3)]
    coeff=dict(dense=dense,tucker=projected(dense,modes),random=projected(dense,random))
    def predict(y,past,f):
        d=old.predict(base,"direct",y,past,f)
        a=phi(y,f)
        v={k:d+a@c.ravel() for k,c in coeff.items()}
        v["wrong"]=d+np.roll(a,1,axis=0)@coeff["tucker"].ravel()
        v.update(direct=d,open=old.predict(base,"open",y,past,f))
        return v
    records=[]
    def add(kind,key,t,ref,pred):
        for label,value in pred.items():
            squared=(value-ref)**2
            records.append((kind,*key,t,label,float(squared.sum()),squared.size))
    test=[(key,p) for key,p in panels.items() if key[1]>=4 and key[2]==2]
    for key,p in test:
        width,rep,view=key
        alt=panels[width,rep,1]
        for t in old.windows(p,width):
            y,past,f=old.context(p,t,10)
            true=p[0][:,t:t+10]
            pred=predict(y,past,f)
            add("all",key,t,true,pred)
            by,ba,bf=old.context(alt,t,10)
            if not (np.array_equal(past[0,-4:],ba[0,-4:]) and f[0,0]==bf[0,0]
                    and np.any(past[0,:-4]!=ba[0,:-4]) and f[0].sum()!=bf[0].sum()):continue
            dist=np.abs(y[:,-1,None]-by[None,:,-1])
            j=dist.argmin(1); i=np.flatnonzero(dist[np.arange(len(y)),j]<=.025); j=j[i]
            if not len(i):continue
            bpred=predict(by,ba,bf); btrue=alt[0][:,t:t+10]
            subtract=lambda lhs,rhs: (lhs[i]-y[i,-1:])-(rhs[j]-by[j,-1:])
            add("branch",key,t,subtract(true,btrue),
                {**{k:subtract(v,bpred[k]) for k,v in pred.items()},"zero":np.zeros((len(i),10))})
    import csv
    with (out/"landmarks.csv").open("w",newline="") as stream:
        w=csv.writer(stream);w.writerow(["kind","width","rep","variant","time","model","sse","n"]);w.writerows(records)
    averages={}
    for kind in sorted({r[0] for r in records}):
        for label in sorted({r[5] for r in records if r[0]==kind}):
            a={}
            for rep in (4,5):
                scores=[]
                for width in sorted({r[1] for r in records if r[0]==kind and r[2]==rep and r[5]==label}):
                    v=[r for r in records if r[0]==kind and r[1]==width and r[2]==rep and r[5]==label]
                    scores.append((sum(r[6] for r in v)/sum(r[7] for r in v))**.5)
                a[str(rep)]=float(np.mean(scores))
            averages[kind+"/"+label]=dict(repeats=a,mean=float(np.mean(list(a.values()))))
    np.savez_compressed(out/"weights.npz",**coeff,center=center,scale=scale)
    (out/"scores.json").write_text(json.dumps(averages,indent=2,allow_nan=False)+"\n")
    print({k:round(v["mean"],6) for k,v in averages.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("panels",type=Path,nargs=3)
    args=p.parse_args()
    sys.path.insert(0,str(args.previous.resolve()))
    import erk
    args.out.mkdir(parents=True,exist_ok=True)
    run(erk,args.panels,args.out)
