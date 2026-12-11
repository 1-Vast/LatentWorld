"""Train-only Stage 2 utility corrections. Scores increase with functional benefit."""
import numpy as np
from itertools import combinations,product
from direction import center,loss,report

def splits(d,pool):
    out=[]
    for a,b in combinations(sorted(set(d.ids[pool])),2):
        test=pool[np.isin(d.ids[pool],[a,b])]
        tr=pool[~np.isin(d.ids[pool],[a,b])]
        pairs=[(i,j) for i in test for j in test if d.ids[i]!=d.ids[j] and d.stage[i]==d.stage[j] and d.stage[i] in d.stage[tr]]
        if pairs:out.append((tr,np.asarray(pairs)))
    return out

def stage_center(x,st):
    z=x.copy()
    for t in np.unique(st):z[st==t]-=x[st==t].mean(0)
    return z

def inputs(d,tr,pairs,weights=None):
    i,j=pairs.T
    stage=d.stage[tr]
    def means(x,labels):
        lookup={t:x[stage==t].mean(0) for t in set(stage)}
        return np.stack([lookup[t] for t in labels])
    yt=d.y[tr]; b=means(yt,d.stage[i]); resid=stage_center(center(yt),stage)
    scale=max(float(np.sqrt(np.mean(center(yt)**2))),1e-5)
    t=resid/scale; u=center(yt)/scale
    raw=[t,center(t*np.exp(np.clip(u-u.max(1,keepdims=True),-12,0))),center(np.sign(t)*np.sqrt(abs(t))),
         center((np.argsort(np.argsort(yt,axis=1),axis=1)/(yt.shape[1]-1))-.5),center(np.exp(2*(u-u.max(1,keepdims=True))))]
    targets=np.concatenate([stage_center(v,stage) for v in raw],axis=1)
    sm=d.mid[tr];ss=d.start[tr]; delta=sm-ss
    var=sm.var(0)+delta.var(0); keep=np.argsort(-var,kind='stable')[:4096]
    screened=stage_center(sm[:,keep],stage)
    cov=(screened.T@t)/np.maximum(np.sqrt((screened**2).sum(0))[:,None],.1)
    supercols=keep[np.argsort(-(cov**2).sum(1),kind='stable')[:128]]
    configs=[(keep[:128],False),(keep[:1024],True),(keep,False),(supercols,False),(keep[:512],False)]
    preds=[]
    for k,(c,displacement) in enumerate(configs):
        train=(delta if displacement else sm)[:,c]
        m=means(train,d.stage[i]);den=np.maximum(np.vstack([ss[:,c],sm[:,c]]).std(0),.2)
        z=stage_center(train,stage)/den
        shift=d.mid[j][:,c]-d.start[j][:,c]
        own=(d.mid[i][:,c]-d.start[i][:,c] if displacement else d.mid[i][:,c])
        wrong=(shift if displacement else d.start[i][:,c]+shift)
        q=np.vstack([(own-m)/den,(wrong-m)/den])
        projection=None
        if k==4:
            sx=stage_center(ss[:,c],stage)/den
            qs=(d.start[i][:,c]-means(ss[:,c],d.stage[i]))/den
            kk=sx@sx.T; reg=max(np.trace(kk)/len(kk),1e-5)
            coef=np.linalg.solve(kk+np.eye(len(kk))*reg,z)
            projection=(sx,coef)
            z=z-kk@coef;q=q-np.vstack([qs,qs])@sx.T@coef
        gram=z@z.T; cross=q@z.T
        normal=max(np.trace(gram)/len(gram),1e-5)
        kg=gram/normal;kq=cross/normal
        for h in range(4):
            if h>=2:
                kg=np.exp(-np.maximum(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram,0)/(2*normal))
                kq=np.exp(-np.maximum((q*q).sum(1)[:,None]+gram.diagonal()[None,:]-2*cross,0)/(2*normal))
            reg=[.12,2.,.12,2.][h]
            alpha=np.linalg.solve(kg+reg*np.eye(len(kg)),targets)
            pred=(kq@alpha)*scale
            if weights is not None:
                weights[k,h]=dict(genes=c,scale=scale,den=den,basis=z,normal=normal,alpha=alpha,
                    centers={t:train[stage==t].mean(0) for t in set(stage)},projection=projection,train=tr)
            preds.extend([(k,f,h,v) for f,v in enumerate(np.split(pred,5,axis=1))])
    out={(k,f,h):v for k,f,h,v in preds}
    return b,np.stack([out[k] for k in SPECS]).astype('float32')

SPECS=list(product(range(5),range(5),range(4)))
SPECS=[SPECS[i] for i in np.random.default_rng(94051).permutation(100)]
STEPS=[0.,.25,.5,1.,-.5]
def measured_direct(d,tr,pairs):
    """Direct ridge with access to the same measured midpoint, source and protocol."""
    i=pairs[:,0]
    ranks=np.var(d.mid[tr],axis=0)+np.var(d.mid[tr]-d.start[tr],axis=0)
    c=np.argsort(-ranks,kind='stable')[:128]
    den=np.maximum(np.vstack([d.start[tr][:,c],d.mid[tr][:,c]]).std(0),.2)
    stages=(d.stage[:,None]==np.unique(d.stage[tr])[None,:])*np.sqrt(len(c))
    x=np.column_stack([d.start[:,c]/den,d.mid[:,c]/den,stages])
    x-=x[tr].mean(0);g=x[tr]@x[tr].T
    alpha=np.linalg.solve(g+np.eye(len(tr))*max(np.trace(g)/len(tr),1e-7),d.y[tr]-d.y[tr].mean(0))
    return d.y[tr].mean(0)+(x[i]@x[tr].T)@alpha

def select(d,inner):
    """Each proposal is evaluated on held training origins with equal origin/stage weight."""
    if not inner:return [0.]*100,[]
    ys=[];bs=[];xs=[];keys=[];flips=[];offset=0
    for pairs,(b,x) in inner:
        i,j=pairs.T;ys.append(d.y[i]);bs.append(b);xs.append(x[:,:len(i)]);keys.extend(zip(d.ids[i],d.stage[i]))
        lookup={tuple(p):k for k,p in enumerate(pairs)}
        for l,(a,c) in enumerate(pairs):
            if a>=c:continue
            v,w=d.y[[a,c]].argmax(1)
            if v!=w:flips.append((offset+l,offset+lookup[c,a],v,w))
        offset+=len(i)
    y=np.concatenate(ys);b=np.concatenate(bs);x=np.concatenate(xs,axis=1)
    weights=np.zeros(len(y))
    for g,c in set(keys):
        ix=np.array([v==(g,c) for v in keys]);nstage=len({s for o,s in keys if o==g})
        weights[ix]=1/(len({o for o,s in keys})*nstage*ix.sum())
    unit=max(np.sqrt(np.mean(center(y)**2)),1e-5);f=np.array(flips,dtype=int).reshape(-1,4).T
    def value(corr):
        p=b+corr; regret=weights@loss(y,p)/unit
        margin=0.
        if f.shape[1]:
            l,r,a,c=f
            truth=np.minimum(y[l,a]-y[l,c],y[r,c]-y[r,a])/unit
            fail=((p[l,a]-p[l,c]<=1e-10).astype(float)+(p[r,c]-p[r,a]<=1e-10).astype(float))/2
            margin=np.mean(fail*truth)
        mse=weights@np.mean(center(p-y)**2,axis=1)/unit**2
        return float(regret+.2*margin+.001*mse)
    cur=np.zeros_like(b);last=value(cur);log=[];path=[]
    for rnd,proposal in enumerate(x):
        scores=[last]+[value((1-abs(s))*cur+s*proposal) for s in STEPS[1:]]
        k=int(np.argmin(scores));s=STEPS[k];before=last
        if scores[k]>=last-1e-10:s=0.;k=0
        if s:cur=(1-abs(s))*cur+s*proposal
        last=scores[k];path.append(s);log.append([rnd+1,s,before,last])
    return path,log

def mix(b,x,path):
    pred=np.zeros_like(x[0],dtype=float)
    for w,r in zip(path,x):
        if w:pred=(1-abs(w))*pred+w*r
    m,n=np.split(pred,2)
    return b+m,b+n

