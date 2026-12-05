"""A fixed response plus a direction learned on training origins from measured functional outcomes."""
from itertools import combinations
from types import SimpleNamespace
from pathlib import Path
import json,hashlib,pickle
import numpy as np

def center(a):return a-a.mean(axis=-1,keepdims=True)
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tie(p):
    best=np.isclose(p,p.max(axis=-1,keepdims=True),rtol=0,atol=1e-10)
    return best/best.sum(axis=-1,keepdims=True)
def loss(y,p):return y.max(axis=-1)-np.sum(y*tie(p),axis=-1)
def pack(rows,acts,tag):
    assert rows
    g,c,s,m,y=map(np.array,zip(*rows))
    return SimpleNamespace(ids=g.astype(str),stage=c.astype(str),start=s,mid=m,y=y,acts=list(acts),name=tag)
def report(x,rows):
    # Average splits within each actual menu, then stages within each biological origin.
    group={}
    for (g,c),v in zip(rows,x):group.setdefault((str(g),str(c)),[]).append(float(v))
    groups={}
    for (g,c),v in group.items():groups.setdefault(g,[]).append(np.mean(v))
    return {g:float(np.mean(v)) for g,v in sorted(groups.items())}
def average(x,rows):return float(np.mean(list(report(x,rows).values())))
def dual(z,test,reg,target):
    k=z@z.T
    A=k+np.eye(len(k))*max(np.trace(k)/len(k)*reg,1e-7)
    alpha=np.linalg.solve(A,target)
    return (test@z.T)@alpha,alpha

def design(d):
    splits=[]; groups=np.unique(d.ids)
    for hold in combinations(groups,2):
        tr=np.flatnonzero(~np.isin(d.ids,hold));te=np.flatnonzero(np.isin(d.ids,hold))
        pairs=[(i,j) for i in te for j in te if d.stage[i]==d.stage[j] and d.ids[i]!=d.ids[j] and np.any(d.stage[tr]==d.stage[i])]
        if pairs:splits.append(Fold(d,tr,pairs))
    return splits

class Fold:
    def __init__(self,d,tr,pairs):
        self.tr=tr;self.i,self.j=np.array(pairs).T
        self.rows=[(d.ids[h],d.stage[h]) for h in self.i]
        def stats(a):
            return np.stack([a[tr[d.stage[tr]==t]].mean(0) if (d.stage[tr]==t).any() else a[tr].mean(0) for t in d.stage])
        self.y=d.y[self.i]
        self.B=stats(d.y)
        self.b=self.B[self.i]
        self.scale=max(np.sqrt(np.mean(center(d.y[tr])**2)),1e-7)
        self.z={}; self.r={};self.weights={}
        features=np.var(d.mid[tr]-d.start[tr],axis=0)+np.var(d.mid[tr],axis=0)
        cols=np.argsort(-features,kind='stable')[:128]
        X=d.start[:,cols];M=d.mid[:,cols];shift=M-X
        scales=np.maximum(np.vstack([M[tr],X[tr]]).std(0),.2)
        x=(X-stats(X))/scales;m=(M-stats(M))/scales;dv=(shift-stats(shift))/scales
        iq,jq=self.i,self.j
        # Same starting RNA for own and swapped displacement, same prefix for every pair.
        wrong=(X[iq]+shift[jq]-stats(M)[iq])/scales
        for k in range(5):
            blocks=[(m,m[iq],wrong),(dv,dv[iq],dv[jq]),(np.c_[x,m],np.c_[x[iq],m[iq]],np.c_[x[iq],wrong]),(m,m[iq],wrong),(dv,dv[iq],dv[jq])]
            full,own,swap=blocks[k]
            z=full[tr]
            projection=None
            if k in (3,4):
                _,sv,vt=np.linalg.svd(z,full_matrices=False)
                rank=min(4,max(1,int(np.sum(sv>1e-7))))
                projection=vt[:rank].T/np.maximum(sv[:rank]/np.sqrt(len(tr)),.25)
                z,own,swap=z@projection,own@projection,swap@projection
            self.z[k]=(z,np.vstack([own,swap]));self.weights['projection'+str(k)]=projection
        target=center(d.y-self.B)/self.scale;yt=center(d.y)/self.scale
        ytr=d.y[tr];top=ytr.max(1,keepdims=True);centered_b=center(self.B[tr])/self.scale
        resid=target[tr]
        # All alternatives encode a change in relative utility across the whole menu.
        centered_target=center(yt[tr])
        def soft(a):
            u=np.exp(a-a.max(axis=1,keepdims=True));return u/u.sum(1,keepdims=True)
        values=[resid,center(resid*np.exp(-np.minimum((top-ytr)/self.scale,20))),
            center(soft(centered_target*2)-soft(centered_b*2))*np.sqrt(ytr.shape[1]),
            center(np.sign(resid)*np.sqrt(abs(resid))),
            center((tie(ytr)-soft(centered_b*2)))*np.sqrt(ytr.shape[1])]
        self.targets=[]
        for t in values:
            self.targets.append(np.stack([t[h]-t[d.stage[tr]==d.stage[tr[h]]].mean(0) for h in range(len(tr))]))
        stage=(d.stage[:,None]==np.unique(d.stage[tr])[None,:]).astype(float)*np.sqrt(X.shape[1])
        xx=(X-X[tr].mean(0))/scales
        direct=np.c_[xx,stage];direct-=direct[tr].mean(0)
        self.direct=self.b+dual(direct[tr],direct[iq],1,center(d.y[tr]-self.B[tr]))[0]
        self.direct2=d.y[tr].mean(0)+dual(direct[tr],direct[iq],1,d.y[tr]-d.y[tr].mean(0))[0]
        self.weights.update(cols=cols,scales=scales,B=self.B,train=tr,pairs=np.array(pairs),scale=self.scale)
    def candidate(self,idx):
        k,kind,reg=catalog()[idx]
        z,q=self.z[k]
        p,alpha=dual(z,q,reg,self.targets[kind]);p=p*self.scale
        self.weights[idx]=alpha
        return np.split(p,2)
def catalog():
    # Fixed before the independent menus are opened. Interleaving avoids block-order privilege.
    from itertools import product
    specs=list(product(range(5),range(5),[.04,.25,1.,4.]))
    return [specs[i] for i in np.random.default_rng(120427).permutation(len(specs))]
def blend(f,path):
    own=np.zeros_like(f.b);swap=own.copy()
    for j,w in enumerate(path):
        if w:
            p,q=f.candidate(j);own=(1-w)*own+w*p;swap=(1-w)*swap+w*q
    return f.b+own,f.b+swap

