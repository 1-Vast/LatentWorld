"""Frozen common-response regression and first-stage information controls."""
import numpy as np

KINDS=("linear","reliable","supervised","cosine","rbf","wide","square","absolute","truncated","interaction")
STEPS=(.35,.7,.2,.5,.12,.8,.25,.45,.6,.15)
R=(.1,1.,.03,2.,.3,.7,.05,3.,.2,.8)
SPECS=[(kind,STEPS[(k+j)%10],R[(2*k+j)%10],(8,16,32,64,128,256,512,24,48,96)[(k+j)%10])
       for k in range(10) for j,kind in enumerate(KINDS)]


def ridge(x, y, penalty):
    gram=x@x.T
    reg=max(np.trace(gram)/max(1,len(x)),1e-10)*penalty
    return x.T@np.linalg.solve(gram+reg*np.eye(len(x)),y)


def first(d, tr, ids):
    out=[]
    for i in ids:
        use=np.array([j for j in tr if d.protocol[j]==d.protocol[i] and j!=i],int)
        if not len(use):
            use=np.array([j for j in tr if j!=i],int)
        if not len(use):raise ValueError("need an independent first-stage anchor")
        s=d.s[use];delta=d.delta[use];mu=delta.mean(0)
        if len(use)>1 and np.max(np.ptp(s,axis=0))>1e-9:
            ds=s-s.mean(0)
            # Dual weights; never form a genes-by-genes matrix.
            gram=ds@ds.T
            reg=max(np.trace(gram)/len(use),1e-8)
            mu=mu+(d.s[i]-s.mean(0))@ds.T@np.linalg.solve(gram+reg*np.eye(len(use)),delta-mu)
        out.append(mu)
    return np.array(out)


class Design:
    def __init__(self, x, reps, targets, spec):
        kind,_,_,size=spec
        self.kind=kind
        var=x.var(0)
        within=np.mean([r.var(0) for r in reps],axis=0)
        if kind=="reliable":
            importance=var/(within+.05)
        elif kind=="supervised":
            importance=np.sqrt(np.mean(((x-x.mean(0)).T@(targets-targets.mean(0)))**2,1))/(np.sqrt(var)+.05)
        else:
            importance=var
        n=size*(4 if kind=="wide" else 1)
        self.idx=np.argsort(-importance,kind="stable")[:min(n,len(var))]
        self.scale=np.maximum(x[:,self.idx].std(0),.2)
        self.center=x[:,self.idx].mean(0)
        self.ref=(x[:,self.idx]-self.center)/self.scale
        self.basis=np.linalg.svd(self.ref,full_matrices=False)[2][:2] if kind=="truncated" else None
        self.mean=self.raw(x).mean(0)

    def raw(self, x):
        v=(x[:,self.idx]-self.center)/self.scale
        if self.kind=="cosine":
            z=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
            return z@(self.ref/np.maximum(np.linalg.norm(self.ref,axis=1,keepdims=True),1e-8)).T
        if self.kind=="rbf":
            return np.exp(-((v[:,None,:]-self.ref[None,:,:])**2).mean(2)/2)
        if self.kind=="square":return v*v
        if self.kind=="absolute":return abs(v)
        if self.kind=="truncated":return v@self.basis.T
        if self.kind=="interaction":return np.tanh(v)*(v-self.ref.mean(0))
        return v

    def __call__(self, x):
        return self.raw(x)-self.mean


class Head:
    def __init__(self, baseline):
        self.base=baseline.copy()
        self.blocks=[]

    def predict(self,x):
        p=np.tile(self.base,(len(x),1))
        for design,coef in self.blocks:p+=design(x)@coef
        return p

    def propose(self,x,reps,y,spec,current):
        design=Design(x,reps,y,spec)
        coef=spec[1]*ridge(design(x),y-current,spec[2])
        return design,coef


def metrics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    i,j=np.triu_indices(len(y),1)
    dy=y[i]-y[j]; dp=p[i]-p[j]
    pick=np.isclose(p,p.max(),atol=1e-9,rtol=0)
    tie=abs(dp)<1e-9
    pairloss=np.where(tie,abs(dy)/2,np.where(dp*dy<0,abs(dy),0))
    return dict(regret=float(y.max()-y[pick].mean()),hit=float(np.mean(np.isclose(y[pick],y.max(),atol=1e-9,rtol=0))),
                pair_regret=float(pairloss.mean()),branch=float(np.sqrt(np.mean((dy-dp)**2))))


def loss(y,p):
    m=metrics(y,p)
    return m["regret"]+.25*m["pair_regret"]
