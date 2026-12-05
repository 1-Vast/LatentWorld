"""Fit one shared treatment multiplier with a separate normalizer per training culture."""
from pathlib import Path
import json
import sys
from itertools import combinations,product
import numpy as np
from model import ACTIONS, KEYS, make_inputs, distance, logs, norm, summary


def choices(p,training,key):
    i,j=KEYS[key]
    keep=[k for k in training if KEYS[k][1]==j]
    initial=p[0]
    mid=p[1+i]
    ends=np.stack([p[4+k] for k in keep])
    origin=np.stack([p[1+KEYS[k][0]] for k in keep])
    historical=np.vstack((initial,origin,ends)).mean(0)
    mass=.05
    origin=(1-mass)*origin+mass*historical
    ends=(1-mass)*ends+mass*historical
    aim=ends.mean(axis=0)
    logw=np.zeros_like(mid)
    for _ in range(48):
        pred=norm(origin*np.exp(logw))
        logw+=logs(aim)-logs(pred.mean(0))
        logw=np.clip(logw-logw.max(),-35,0)
    drug=p[1+j]
    measured=logs((1-mass)*drug+mass*historical)-logs((1-mass)*initial+mass*historical)
    q={}
    for a in (0.,.25,.5,.75,1.):
        q["fitted",a]=norm(mid*np.exp(a*logw))
        q["probe",a]=norm(mid*np.exp(np.clip(a*measured,-30,30)))
        q["direct",a]=(1-a)*mid+a*drug
        q["direct additive",a]=norm(np.maximum(mid+a*(drug-initial),1e-14))
        q["direct log",a]=norm(np.exp(logs(mid)+np.clip(a*measured,-30,30)))
    return q


def run(counts,axis,conditional):
    agg={};branch={};fold=[];anticancer={}
    for held in range(3):
        tr=[k for k in range(8) if KEYS[k][0]!=held]
        test=[k for k in range(8) if k not in tr]
        scores={}
        for v in range(3):
            if v==held:continue
            ta=[k for k in tr if KEYS[k][0]!=v]
            ev=[k for k in tr if k not in ta]
            p,_,_=make_inputs(counts,ta,axis,conditional)
            for k in ev:
                if not any(KEYS[a][1]==KEYS[k][1] for a in ta):
                    continue
                for key,val in choices(p,ta,k).items():
                    scores.setdefault(key,[]).append(distance(val,p[4+k])["JSD"])
        best={}
        for fam in ("fitted","probe","direct"):
            options=[k for k in scores if k[0].startswith(fam)]
            best[fam]=min(options,key=lambda k:np.mean(scores[k]))
        vals={}; truth=[]
        p,_,_=make_inputs(counts,tr,axis,conditional)
        for k in test:
            q=choices(p,tr,k)
            for name,w in {"carry":None,**best,"fixed fitted":("fitted",1.),"fixed probe":("probe",1.)}.items():
                val=p[1+KEYS[k][0]] if w is None else q[w]
                vals.setdefault(name,[]).append(val)
            truth.append(p[4+k])
        fold.append({"held":ACTIONS[held],"selected":best})
        for name,out in vals.items():
            avg=summary([distance(x,y) for x,y in zip(out,truth)])
            agg.setdefault(name,[]).append(avg)
            for k,x,y in zip(test,out,truth):
                if set(KEYS[k])=={0,2}:
                    anticancer.setdefault(name,[]).append(distance(x,y))
            err=[.5*np.sum(abs((out[k]-out[j])-(truth[k]-truth[j]))) for k,j in combinations(range(len(out)),2)]
            branch.setdefault(name,[]).append(float(np.mean(err)))
    return dict(mean={n:summary(v) for n,v in agg.items()},branch={n:float(np.mean(v)) for n,v in branch.items()},
                by_first=agg,fold=fold,anticancer_switches={n:summary(v) for n,v in anticancer.items()})


if __name__=="__main__":
    c=np.load(sys.argv[1])["reads"];out={}
    for axis,cond in product(("baseline","train"),(False,True)):
        out[axis+"/"+str(cond)]=run(c,axis,cond)
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2))
