"""Compare open-loop predictions with updates from separately measured middle cells."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SCALES = (0., .25, .5, 1., 1.5)
PENALTIES = (.01, .1, 1., 10., 100.)
BUDGETS = ("one", "two", "all")


def fit(x, y, group, penalty=1.):
    _, g, counts = np.unique(group, return_inverse=True, return_counts=True)
    w = 1. / counts[g]
    w /= w.sum()
    origin = w @ x
    base = w @ y
    features = (x - origin) * np.sqrt(w[:, None])
    response = (y - base) * np.sqrt(w[:, None])
    gram = features @ features.T
    reg = max(np.trace(gram), 1e-10) * penalty
    weights = features.T @ np.linalg.solve(gram + reg*np.eye(len(x)), response)
    return origin, base, weights


def predict(model, x):
    origin, base, weights = model
    return (x-origin) @ weights + base


def score(pred, y):
    return np.sqrt(np.mean((pred-y)**2, axis=-1))


def weights_for_ids(group):
    h = lambda text: hashlib.sha256(text.encode()).digest()
    ordered = sorted(set(group), key=lambda g: h("innovation/"+str(g)))
    return np.array([ordered.index(k) % 4 for k in group])


def ensemble_draws(rows, arm_layout, seed=96):
    # Each row contains one measured population or a pair of sister populations.
    rng = np.random.default_rng(seed)
    first, second = [], []
    for arms in rows:
        obs = []
        for cells in arms:
            if len(cells) == 0:
                obs.append(np.full((2, 32, cells.shape[-1]), np.nan))
                continue
            ids = np.stack([rng.permutation(len(cells))[:2] for _ in range(32)])
            obs.append(np.stack([cells[ids[:, 0]], cells[ids].mean(1)]))
        val = obs[0] if arm_layout == 1 else obs[0]-obs[1]
        first.append(val[0])
        second.append(val[1])
    return np.stack(first, axis=1), np.stack(second, axis=1)


def larry(archive, cells):
    with np.load(archive) as f, np.load(cells) as raw:
        ids = raw["clone"]
        counts = raw["counts"]
        pos = {k:i for i,k in enumerate(f["clone"])}
        x = f["x"][[pos[i] for i in ids]]
        assert np.array_equal(counts, f["count"][[pos[i] for i in ids]])
        g = ids.astype(str)
        mid = (counts[:,1:3]>0).all(1)
        end = (counts[:,3:]>0).all(1)
        strata = 2*mid+end
        fold = np.full(len(g), -1)
        for value in np.unique(strata):
            ix = sorted(np.flatnonzero(strata==value), key=lambda i: hashlib.sha256(
                ("v4-outer/"+str(ids[i])).encode()).digest())
            fold[ix] = np.arange(len(ix))%5
        assert np.sum(mid & end)==15 and mid.sum()==114 and end.sum()==44
        row, stage, measured = (raw[k] for k in ("row","stage","x"))
        by_unit = [[measured[(row==i)&(stage==j)] for j in (1,2)] for i in range(len(ids))]
        draws = ensemble_draws(by_unit, 2)
        m = x[:,1]-x[:,2]
        y = x[:,3]-x[:,4]
        m[~mid] = np.nan
        y[~end] = np.nan
        roles = [(np.flatnonzero((fold!=k)&(fold!=(k+1)%5)), np.flatnonzero(fold==(k+1)%5),
                  np.flatnonzero(fold==k)) for k in range(5)]
        return x[:,0], m, y, (*draws,m[None]), g, roles


def jerber(root):
    with np.load(root/"development-panels.npz") as panel, np.load(root/"jerber.npz") as full, np.load(root/"pop.npz") as pop:
        mask = panel["Jerber_split"]!="omit"
        row = panel["Jerber_rows"][mask]
        role = panel["Jerber_split"][mask]
        group = panel["Jerber_group"][mask]
        x, m, y = full["mean"][row].transpose(1,0,2)
        sampled = pop["draws"][row,1]
        assert all(len(set(v))==10 for v in pop["indices"][row,1])
        first, second = ensemble_draws([[v] for v in sampled],1)
        parts = tuple(np.flatnonzero(role==k) for k in ("train","dev","test"))
        for i,ix in enumerate(parts):
            for j in range(i):
                assert not set(group[ix]).intersection(group[parts[j]])
        return x, m, y, (first,second,m[None]), group, [parts]


def train_base(x,m,y,g,ix):
    def fitted(target):
        j = ix[np.isfinite(target[ix]).all(1)]
        return fit(x[j],target[j],g[j])
    return fitted(m), fitted(y)


def models(data, train):
    x,m,y,_,g,_=data
    complete = train[np.isfinite(m[train]).all(1)&np.isfinite(y[train]).all(1)]
    blocks = weights_for_ids(g[train])
    mid_pred = np.empty_like(m)
    end_pred = np.empty_like(y)
    for k in np.unique(blocks):
        observed = train[blocks==k]
        mb,yb=train_base(x,m,y,g,train[blocks!=k])
        mid_pred[observed]=predict(mb,x[observed])
        end_pred[observed]=predict(yb,x[observed])
    # A zero discrepancy leaves the blind forecast exactly unchanged.
    wm = fit(m[complete]-mid_pred[complete],y[complete]-end_pred[complete],g[complete])[2]
    direct = [fit(np.column_stack([x[complete],m[complete]]),y[complete],g[complete],a) for a in PENALTIES]
    return (*train_base(x,m,y,g,train), wm, direct)


def examine(data, pack, ix, budget, choice=None):
    x,m,y,draws,g,_=data
    ix=ix[np.isfinite(m[ix]).all(1)&np.isfinite(y[ix]).all(1)]
    mfit,yfit,wm,direct=pack
    obs=draws[budget][:,ix]
    mid, blind = predict(mfit,x[ix]), predict(yfit,x[ix])
    target=y[ix]
    assert np.isfinite(obs).all()
    measured = np.broadcast_to(x[ix],obs.shape)
    delta=(obs-mid)@wm
    reg=[blind+b*delta for b in SCALES]
    end=[predict(f,np.concatenate((measured,obs),axis=-1)) for f in direct]
    if choice is None:
        def macro(v):
            r=score(v,target).mean(0)
            return float(np.mean([r[g[ix]==i].mean() for i in np.unique(g[ix])]))
        a=list(map(macro,reg))
        b=list(map(macro,end))
        return dict(scale=int(np.argmin(a)),penalty=int(np.argmin(b)),dev_update=a,dev_direct=b)
    b=SCALES[choice["scale"]]
    wrong=[]
    for j in range(len(ix)):
        peer=np.flatnonzero(g[ix]!=g[ix[j]])
        v=blind[j]+b*(obs[:,peer]-mid[j]) @ wm
        wrong.append(float(score(v,target[j]).mean()))
    predictions=dict(update=reg[choice["scale"]],direct=end[choice["penalty"]],
                     blind=blind[None], common=np.broadcast_to(yfit[1],blind.shape)[None])
    losses={k:score(v,target).mean(0) for k,v in predictions.items()}
    losses["swapped"]=np.array(wrong)
    return dict(ids=g[ix],truth=target,wrong=np.array(wrong),**predictions),losses


def run(data,name,out):
    x,m,y,draws,g,parts=data
    selected=[]
    for fit_rows,dev,test in parts:
        pack=models(data,fit_rows)
        selected.append([examine(data,pack,dev,b) for b in range(3)])
    (out/(name+"-frozen.json")).write_text(json.dumps(selected,indent=2,allow_nan=False))
    records={b:[] for b in BUDGETS}
    for k,(tr,dev,test) in enumerate(parts):
        pack=models(data,np.r_[tr,dev] if name=="larry" else tr)
        for j,b in enumerate(BUDGETS):
            arrays,loss=examine(data,pack,test,j,selected[k][j])
            records[b].extend(dict(id=str(i),**{key:float(v[u]) for key,v in loss.items()})
                              for u,i in enumerate(arrays["ids"]))
            np.savez_compressed(out/f"{name}-{k}-{b}.npz",**arrays)
    ans={}
    for b,rows in records.items():
        units=sorted(set(row["id"] for row in rows))
        losses={key:np.array([np.mean([row[key] for row in rows if row["id"]==uid])
                              for uid in units]) for key in rows[0] if key!="id"}
        di=losses["update"]-losses["blind"]
        rng=np.random.default_rng(17)
        draw=rng.integers(len(di),size=(5000,len(di)))
        ans[b]=dict(n=len(units),mean={key:float(v.mean()) for key,v in losses.items()},
                    paired_improve=int((di<0).sum()),paired_update_minus_blind_ci95=np.quantile(di[draw].mean(1),[.025,.975]).tolist(),
                    units=rows)
    return ans


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--clones",type=Path,required=True)
    ap.add_argument("--cells",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    results={n:run(d,n,a.out) for n,d in (("larry",larry(a.clones,a.cells)),("jerber",jerber(a.raw)))}
    (a.out/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps({k:{b:r["mean"] for b,r in v.items()} for k,v in results.items()}))
