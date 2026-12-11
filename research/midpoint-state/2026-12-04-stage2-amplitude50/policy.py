"""Menu breakpoints, out-of-origin amplitude learning and regret accounting."""
from collections import defaultdict
from itertools import combinations
import hashlib,json
import numpy as np

def firstbest(p):
    return np.isclose(p,p.max(),rtol=0,atol=1e-10)
def regret(y,p):
    return float(y.max()-y[firstbest(p)].mean())
def feat(b,r,dist,scale):
    top=np.argmax(b);v=r-r[top];use=v>1e-12
    crossing=min(np.min((b[top]-b[use])/v[use]),3.) if use.any() else 3.
    return np.array([min(3.,max(0,crossing)),min(3,float(np.ptp(r)/scale)),min(float(dist),5.),min(3.,float(np.sort(b)[-1]-np.sort(b)[-2])/scale)])
def buildrows(datasets,lane,name):
    out=[]
    for study,rows in datasets.items():
        people={k for row in rows for k in [row['id']]}
        for person in sorted(people):
            matches=[row for row in rows if row['id']==person]
            for row in matches:
                b,y,scale=row['b'],row['y'],row['scale']
                r=row[lane][0][name];dist=row[lane][1]
                out.append((b,r,y,scale,feat(b,r,dist,scale),1/(len(datasets)*len(people)*len(matches))))
    return out

def basis(features,j):
    family=j%10;level=j//10
    if family==0:return np.ones(len(features))
    c,s,z,g=features.T
    if family==1:return np.clip(1-c/(.35+.24*level),0,1)
    if family==2:return np.clip((s-.1*level)/(.4+.2*level),0,1)
    if family==3:return 1/(1+z/(.35+.35*level))
    if family==4:return np.exp(-g/(.12+.13*level))
    if family==5:return np.exp(-abs(c-(.15+.2*level))/.25)
    if family==6:return np.clip((z-.2*level)/2,0,1)
    if family==7:return np.clip(1-s/(.25+.2*level),0,1)
    if family==8:return (c<=1).astype(float)/(1+z/(.3+.35*level))
    return np.exp(-g/(.2+.2*level))*np.clip(s/(.25+.3*level),0,1)

def score(rows,lambdas):
    loss=0.;mse=0.
    for (b,r,y,sc,ff,w),a in zip(rows,lambdas):
        p=b+a*r
        loss+=w*regret(y,p)/sc
        e=p-y;mse+=w*np.mean((e-e.mean())**2)/sc**2
    return np.array([loss,mse,np.average(lambdas,weights=[rr[5] for rr in rows])])
def rank(s):return tuple(np.round(s,11))
def develop(rows):
    xx=np.stack([v[4] for v in rows]);a=np.zeros(len(rows));before=score(rows,a)
    history=[]
    for j in range(50):
        v=basis(xx,j)
        candidates=[(score(rows,np.clip(a+t*v,0,1)),t) for t in [-1.,-.5,-.2,-.08,.08,.2,.5,1.]]
        best,t=min(candidates,key=lambda q:rank(q[0]))
        accepted=rank(best)<rank(before)
        history.append(dict(round=j+1,before=before.tolist(),candidate=best.tolist(),proposed=t,accepted=bool(accepted),step=t if accepted else 0.))
        if accepted:a=np.clip(a+t*v,0,1);before=best
    return history

def policies(rows):
    # Risk optimal scalar is estimated only from source-held-out training forecasts.
    cross=sum(w*np.mean((r-r.mean())*((y-b)-(y-b).mean()))/sc**2 for b,r,y,sc,_,w in rows)
    power=sum(w*np.var(r)/sc**2 for b,r,y,sc,f,w in rows)
    mse=float(np.clip(cross/max(power,1e-14),0,1))
    vals={0.,1.}
    for b,r,y,sc,f,w in rows:
        i,j=np.triu_indices(len(r),1);dr=r[i]-r[j];valid=abs(dr)>1e-10
        point=(b[j[valid]]-b[i[valid]])/dr[valid]
        vals.update(float(t) for t in point if 0<t<1)
    vals=np.array(sorted(vals));mids=(vals[:-1]+vals[1:])/2
    # Evaluate intervals and genuine ties (randomized equal maxima).
    weights=np.array([v[5] for v in rows]);grid=np.unique(np.r_[vals,mids])
    loss=np.zeros(len(grid));sse=loss.copy()
    for b,r,y,sc,f,w in rows:
        p=b+grid[:,None]*r;m=np.isclose(p,p.max(1,keepdims=True),atol=1e-10,rtol=0)
        loss+=w*(y.max()-(m*y).sum(1)/m.sum(1))/sc
        e=p-y;sse+=w*np.var(e,axis=1)/sc**2
    ix=np.lexsort((grid,sse.round(11),loss.round(11)))[0]; scalar=float(grid[ix])
    hist=develop(rows)
    # Calibrate only the challenger's proposed advantage, using the unguarded full-amplitude policy.
    error=[];mass=[]
    for b,r,y,sc,f,w in rows:
        old=int(np.argmax(b));new=int(np.argmax(b+r))
        if old!=new:
            error.append(((b+r)[new]-(b+r)[old]-(y[new]-y[old]))/sc);mass.append(w)
    if error:
        order=np.argsort(error);cum=np.cumsum(np.array(mass)[order]);qi=np.searchsorted(cum,.75*cum[-1])
        threshold=max(0.,float(np.array(error)[order[qi]]))
    else:threshold=None
    return dict(history=hist,mse=mse,menu=scalar,threshold=threshold,proposals=len(error))
def amplitude(pol,ff):
    a=0.
    for j,h in enumerate(pol['history']):
        if h['step']:a=float(np.clip(a+h['step']*basis(ff[None],j)[0],0,1))
    return a
def apply(record,lane,name,pol,override=None):
    v,dist=record[lane] if override is None else override
    b,scale=record['b'],record['scale'];r=v[name]
    f=feat(b,r,dist,scale);a=amplitude(pol,f)
    full=b+r;j=np.argmax(full);k=np.argmax(b)
    allowed=pol['threshold'] is not None and (full[j]-full[k])/scale>pol['threshold']
    return dict(gate=b+a*r,common=b,full=full,mse=b+pol['mse']*r,scalar_menu=b+pol['menu']*r,
                guarded=full if allowed else b,direct=b+v['direct']),a,float(f[0])

