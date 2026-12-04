"""Fit the dependence weight by the exact held-source energy quadratic on training screens."""
from itertools import combinations
import json
import numpy as np
from scipy.spatial.distance import cdist
from pathlib import Path
import run


def quadratic(beg, end, truth):
    v0, v1 = run.center(beg['scenarios']), run.center(end['scenarios'])
    p0, p1 = beg['weight'], end['weight']
    c = (p0@cdist(v0,v1)@p1-.5*beg['energy_self']-.5*end['energy_self'])/np.sqrt(run.DRUGS)
    a = run.es(v0,p0,truth)
    b = run.es(v1,p1,truth)-a-c
    return np.array([a,b,c])


def distributions(x,y,tr,i):
    specs=run.choose(x,y.mean(-1),tr) if len(tr)>1 else (run.DIRECT[0],run.MIX[0])
    candidates=run.effects(x,y,tr,i,i,specs)
    return candidates['scrambled'],candidates['anchored_self']


def estimate(x,y,tr):
    scores=[]
    for i in tr:
        small=tr[tr!=i]
        b,e=distributions(x,y,small,i)
        scores.append(quadratic(b,e,y[i].mean(-1)))
    a,b,c=np.mean(scores,axis=0)
    assert c >= -1e-9
    if abs(c)<1e-11 and abs(b)<1e-11:
        return .5, True
    return float(np.clip(-b/(2*c),0,1)) if c>1e-11 else float(b<0), False


def main(output):
    ids,_,x,_,primary,follow,matched=run.load_data()
    output.mkdir(exist_ok=True)
    report={}
    for tag,trset,source,target in [('follow_to_first',np.arange(len(ids)),follow,primary),
                                   ('first_to_follow',matched,primary,follow),
                                   ('matched_follow_to_first',matched,follow,primary)]:
        rows=[];weights=[];numerical=[];ties=0
        for l,r in combinations(matched,2):
            tr=trset[(trset!=l)&(trset!=r)]
            t,tie=estimate(x,source,tr);weights.append(t);ties+=tie
            for idx,swap in [(l,r),(r,l)]:
                b,e=distributions(x,source,tr,idx)
                u=np.vstack([b['scenarios'],e['scenarios']])
                w=np.r_[(1-t)*b['weight'],t*e['weight']]
                y=target[idx].mean(-1)
                pred=run.make(u,w)
                score=run.evaluate(pred,y)
                rows.append(score)
                exact=quadratic(b,e,y)
                numerical.append(abs(score['energy']-exact@np.array([1,t,t*t])))
                np.savez_compressed(output/f'{tag}-{idx}-{swap}.npz',u=u,w=w,t=t,truth=y,train=tr)
        report[tag]=dict(t=weights,uninformative=len(weights) if ties==len(weights) else ties,
                         max_formula_error=float(max(numerical)),
                         scores={k:np.mean([r[k] for r in rows]) for k in rows[0] if not k.startswith('pick')})
    (output/'summary.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
