"""Training-only action-centred residuals and sequential development."""
import hashlib, json, pickle
from pathlib import Path
import numpy as np

def write(name, obj):
    Path(name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")

def simplex(a):
    v=np.sort(a,axis=-1)[...,::-1]
    th=(np.cumsum(v,axis=-1)-1)/np.arange(1,a.shape[-1]+1)
    idx=(v>th).sum(axis=-1)-1
    return np.maximum(a-np.take_along_axis(th,idx[...,None],axis=-1),0)

def center(y):
    return y-y.mean(axis=-1,keepdims=True)

def arm_delta(anchor,delta):
    step=(delta-(anchor[0]-anchor[1]))/2
    return simplex(anchor[0]+step)-simplex(anchor[1]-step)

def options():
    for j in range(50):
        k=(17*j)%50
        yield dict(rank=[1,2,4,8,16][k%5],reg=[.1,.45,2,6,16][(k//5+k%5)%5],
                   kind=['linear','rbf','effect','linear','effect'][k//10],
                   quality=[0,.5,1,0,1][(k%5+k//10)%5],step=[1,.7,.5,.35,.2][k//10])

class Block:
    def __init__(self,x,y,precision,s):
        self.cols=np.argsort(-x.var(0),kind='stable')[:128]
        x=x[:,self.cols]
        self.center=x.mean(0); self.scale=np.maximum(x.std(0),.15)
        z=(x-self.center)/self.scale
        self.basis=np.linalg.svd(z,full_matrices=False)[2][:min(s['rank'],len(x)-1)].T
        self.kind=s['kind']
        self.train=z@self.basis
        self.length=max(float(np.sum(self.train**2)/len(x)),1e-8)
        v=self.raw(x); self.avg=v.mean(0)
        features=v-self.avg
        w=np.clip(precision/np.median(precision),.25,4)**s['quality']
        w=w/w.mean()
        if self.kind=='effect':
            # Output directions in the training residual; count only identifiable directions.
            u=np.linalg.svd(center(y)*np.sqrt(w[:,None]),full_matrices=False)[2][:s['rank']]
            y=y@u.T@u
        gram=(features.T*w)@features
        norm=max(float(np.trace(gram)/max(1,min(gram.shape[0],len(x)-1))),1e-6)
        self.coef=np.linalg.solve(gram+np.eye(len(gram))*norm*s['reg'],(features.T*w)@center(y))
    def raw(self,x):
        q=((x-self.center)/self.scale)@self.basis
        if self.kind=='rbf':
            d=np.sum((q[:,None]-self.train[None])**2,axis=2)
            return np.exp(-d/self.length)
        return q
    def __call__(self,x):
        return (self.raw(x[:,self.cols])-self.avg)@self.coef

class Model:
    def __init__(self,base,anchors=None):
        self.base=base;self.anchors=anchors;self.blocks=[]
    def predict(self,x):
        d=np.tile(self.base,(len(x),1))
        for block,alpha in self.blocks:
            d+=alpha*block(x)
        return arm_delta(self.anchors,d) if self.anchors is not None else d
    def proposal(self,fold,s):
        return Block(fold['x'],fold['y']-self.predict(fold['x']),fold['precision'],s)

def drug_loss(y,p):
    gap=y.max(1)-np.sum(y*np.isclose(p,p.max(1,keepdims=True),atol=1e-9,rtol=0),1)/np.isclose(p,p.max(1,keepdims=True),atol=1e-9,rtol=0).sum(1)
    a,b=np.triu_indices(y.shape[1],1);dy=y[:,a]-y[:,b];dp=p[:,a]-p[:,b]
    pairs=np.where(abs(dp)<1e-9,abs(dy)/2,np.where(dy*dp<0,abs(dy),0)).mean(1)
    return gap,pairs

def loss(f,m,task):
    if task=='composition':
        return np.mean((f['vy']-m.predict(f['query']))**2)
    vals=[]
    for q in [f['query'],f['forecast']]:
        p=m.predict(q);y=f['vy']
        regret,pairs=drug_loss(y,p)
        scale=f['scale']
        vals.append(np.mean((regret+.25*pairs)/scale)+.1*np.mean((center(p)-center(y))**2)/scale**2)
    return float(np.mean(vals))

def develop(folds,task):
    ms=[Model(f['base'],f.get('anchors')) for f in folds]
    def objective():
        return float(np.mean([loss(f,m,task) for f,m in zip(folds,ms)]))
    current=objective();rows=[]
    for n,s in enumerate(options(),1):
        blocks=[m.proposal(f,s) for f,m in zip(folds,ms)]
        scores={}
        for alpha in [.125,.25,.5,1.]:
            step=alpha*s['step']
            for m,b in zip(ms,blocks):m.blocks.append((b,step))
            scores[step]=objective()
            for m in ms:m.blocks.pop()
        best=min(scores,key=scores.get)
        use=best if scores[best]<current-1e-12 else 0.
        rows.append(dict(round=n,spec=s,before=current,step=use,best=scores[best],scores=scores))
        if use:
            for m,b in zip(ms,blocks):m.blocks.append((b,use))
            current=scores[best]
    return rows

def fit(f,rounds):
    m=Model(f['base'],f.get('anchors'))
    for r in rounds:
        if r['step']:m.blocks.append((m.proposal(f,r['spec']),r['step']))
    return m

def raw_ridge(x,y,query):
    mu=x.mean(0);scale=np.maximum(x.std(0),.15);z=(x-mu)/scale;q=(query-mu)/scale
    gram=z@z.T;pen=max(np.trace(gram)/len(x),1e-8)
    return y.mean(0)+(q@z.T)@np.linalg.solve(gram+pen*np.eye(len(x)),y-y.mean(0))

def metrics(y,p):
    y=np.array(y);p=np.array(p)
    a,b=np.triu_indices(y.shape[1],1)
    loss1,loss2=drug_loss(y,p)
    return dict(regret=float(loss1.mean()),pair_regret=float(loss2.mean()),branch=float(np.sqrt(np.mean(((y[:,a]-y[:,b])-(p[:,a]-p[:,b]))**2))))

