"""Replay middle-observation scores using measured endpoints and separate primal ridge fits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def ridge(x,y,ids,lam):
    weight = np.array([1./np.sum(ids==g) for g in ids])
    weight /= weight.sum()
    cx,cy = weight@x, weight@y
    x = x-cx
    cov = x.T @ (weight[:,None]*x)
    b = np.linalg.solve(cov+lam*max(np.trace(cov),1e-10)*np.eye(len(cov)),x.T@(weight[:,None]*(y-cy)))
    return lambda u: (u-cx)@b+cy


def verify(args):
    import update
    marks = {}
    def compare(key,a,b):
        delta = float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-10)
        marks[key]=max(marks.get(key,0),delta)
    panels={"larry":update.larry(args.clones,args.cells),"jerber":update.jerber(args.raw)}
    with np.load(args.cells) as z:
        actual=[]
        for row in range(len(z["clone"])):
            sides=[z["x"][(z["row"]==row)&(z["stage"]==s)] for s in (3,4)]
            actual.append(sides[0].mean(0)-sides[1].mean(0) if all(map(len,sides)) else np.full(len(z["gene"]),np.nan))
        endpoint=np.array(actual)
        np.testing.assert_allclose(endpoint,panels["larry"][2],equal_nan=True)
    scores=json.loads((args.run/"scores.json").read_text())
    checks=0
    for name,(x,m,y,drawsets,g,folds) in panels.items():
        lock=json.loads((args.run/(name+"-frozen.json")).read_text())
        for k,(a,b,h) in enumerate(folds):
            tr=np.r_[a,b] if name=="larry" else a
            tst=h[np.isfinite(y[h]).all(1)&np.isfinite(m[h]).all(1)]
            assert not set(g[tst])&set(g[tr])
            mid=np.isfinite(m).all(1)
            end=np.isfinite(y).all(1)
            def pair(ix):
                j,u=ix[mid[ix]],ix[end[ix]]
                return ridge(x[j],m[j],g[j],1),ridge(x[u],y[u],g[u],1)
            mm,yy=pair(tr)
            block={uid:j%4 for j,uid in enumerate(sorted(set(g[tr]),key=lambda v:hashlib.sha256(("innovation/"+str(v)).encode()).digest()))}
            bj=np.array([block[uid] for uid in g[tr]])
            me,ye,gr=[],[],[]
            for v in np.unique(bj):
                u=tr[bj==v]; u=u[mid[u]&end[u]]
                mf,yf=pair(tr[bj!=v])
                me.extend(m[u]-mf(x[u])); ye.extend(y[u]-yf(x[u])); gr.extend(g[u])
            wt=ridge(np.array(me),np.array(ye),np.array(gr),1)
            mixed=tr[mid[tr]&end[tr]]
            for j,budget in enumerate(("one","two","all")):
                label=lock[k][j]
                mul=(0.,.25,.5,1.,1.5)[label["scale"]]
                penalty=(.01,.1,1.,10.,100.)[label["penalty"]]
                mf=ridge(np.c_[x[mixed],m[mixed]],y[mixed],g[mixed],penalty)
                with np.load(args.run/f"{name}-{k}-{budget}.npz") as p:
                    myx=x[tst]
                    obs=drawsets[j][:,tst]
                    correct=lambda d:mul*(wt(d)-wt(np.zeros(x.shape[1])))
                    blind=yy(myx)
                    true=y[tst]
                    compare("raw_truth",p["truth"],true)
                    compare("blind",p["blind"][0],blind)
                    compare("update",p["update"],blind+correct(obs-mm(myx)))
                    compare("direct",p["direct"],np.stack([mf(np.c_[myx,a]) for a in obs]))
                    for n,i in enumerate(tst):
                        peer=g[tst]!=g[i]
                        wrong=blind[n]+correct(obs[:,peer]-mm(x[i]))
                        error=np.sqrt(np.mean((wrong-y[i])**2,axis=-1)).mean()
                        compare("swap",p["wrong"][n],error)
                    for key in ("update","blind","common","direct"):
                        loss=np.sqrt(np.mean((p[key]-true)**2,axis=-1)).mean(0)
                        for i,u in enumerate(tst):
                            row=next(t for t in scores[name][budget]["units"] if t["id"]==str(g[u]))
                            compare("per_unit",row[key],loss[i])
                    checks+=1
    return {"panel_fold_budgets":checks,"max_absolute_difference":marks,"larry_raw_endpoint_rebuilt":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","raw","clones","cells","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    result=verify(a)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)
