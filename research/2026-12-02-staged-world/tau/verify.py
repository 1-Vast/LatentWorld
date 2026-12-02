"""Independent, source-backed replay of split, frozen encoder, and every forecast metric."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betaln, expit
from scipy.stats import beta
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]


def eq(first, second):
    np.testing.assert_allclose(first,second,rtol=2e-9,atol=2e-10)


def data(name):
    cuomo = name.startswith("Cuomo")
    if name=="CuomoCells":
        p = np.load(RESEARCH/"2026-12-01-predictive-state/panel.npz")
        raw = p["draws"].astype(float)
        out = np.concatenate([p["means"],p["stds"]**2],-1)
        g,test,eligible = p["experiment"],p["labels"]=="test",p["labels"]=="train"
        ids = p["unit"]
    else:
        path = RESEARCH/("2026-12-01-server-rollout/inputs/cuomo.npz" if cuomo else "2026-12-01-partial-observation/intervals/jerber_means.npz")
        p = np.load(path)
        raw = out = p["mean"]
        ids = p["unit"]
        ok = np.isfinite(raw).all((1,2)) & (p["cells" if cuomo else "counts"]>=10).all(1)
        if cuomo:
            g,eligible,test = p["experiment"], ok & (p["split"]=="train"),ok & (p["split"]=="test")
        else:
            g,test = p["donor"],ok & (ids=="pool1")
            eligible = ok & (ids=="pool10") & ~np.isin(g,g[test])
            assert not set(g[eligible]) & set(g[test])
        if name=="JerberCells":
            c = np.load(HERE/"Jerber-cell-panel.npz")
            np.testing.assert_array_equal(c["counts"],p["counts"])
            raw = c["draws"].astype(float)
            out = np.concatenate([out,c["var"]],-1)
    hash_id = lambda s:hashlib.sha256(s.encode()).digest()
    if cuomo:
        cal = eligible & np.isin(g,sorted(set(g[eligible]),key=hash_id)[:3])
    else:
        cal = eligible & np.array([hash_id(s)[0]<52 for s in g])
    return raw,out,eligible&~cal,cal,test,ids


def check(name, scores):
    group_macro = lambda x:np.mean([x[groups==s].mean() for s in set(groups)])
    w = np.load(HERE/f"{name}-head.npz")
    a = np.load(HERE/f"{name}-predictions.npz")
    raw,target,fit,cal,test,g = data(name)
    groups = g[test]
    for key,arr in (("rows",test),("fit",fit),("calibration",cal)):
        np.testing.assert_array_equal(a[key],np.flatnonzero(arr))
    assert not (fit & cal | fit & test | cal & test).any()
    np.testing.assert_array_equal(a["groups"],groups)
    eq(a["raw"],raw[test])
    eq(a["actual"],target[test])
    train = raw[fit].reshape(-1,raw.shape[-1])
    eq(w["center"],train.mean(0))
    eq(w["scale"],np.maximum(.05,train.std(0)))
    pcs = lambda x:((x-w["center"])/w["scale"])@w["basis"]/w["pcscale"]
    eq(w["reference"],pcs(train))
    def encoder(x):
        z = pcs(x)
        m = .01+.98*expit(z@w["wm"][1:]+w["wm"][0])
        k = np.exp(np.clip(z@w["wc"][1:]+w["wc"][0],-1.,8.))*w["multiplier"]
        return np.stack([m,m*(1-m)/(1+k),m*k,(1-m)*k])
    eq(a["R5"],encoder(raw[test]))
    eq(a["R5masked"],encoder(np.where(a["mask"],raw[test],w["center"])))
    scores = scores["rounds"]
    y = a["labels"]
    for i in range(1,6):
        for mask in (["","masked"] if i>=3 else [""]):
            m,v,alpha,beta_par = a[f"R{i}{mask}"]
            eq(m,alpha/(alpha+beta_par))
            eq(v,m*(1.-m)/(1.+alpha+beta_par))
            q = scores[f"R{i}"]
            if mask:
                q = q["masked"]
            nll = betaln(alpha,beta_par) - (alpha-1)*np.log(y)-(beta_par-1)*np.log1p(-y)
            eq(q["nll"],group_macro(nll))
            eq(q["mae"],group_macro(abs(m-y)))
            lows,highs = beta.ppf(.1,alpha,beta_par),beta.ppf(.9,alpha,beta_par)
            eq(q["coverage80"],group_macro((y>=lows)&(y<=highs)))
            eq(q["width80"],group_macro(highs-lows))
            ranks = []
            for grp in np.unique(groups):
                local = m[groups==grp]
                values = []
                for i0 in range(local.shape[1]):
                    for i1 in range(i0+1,local.shape[1]):
                        diff = local[:,i1].ravel()[:,None]-local[:,i0].ravel()
                        values.append((np.sign(diff).mean()+1)/2)
                ranks.append(np.mean(values))
            eq(q["stage_concordance"],np.mean(ranks))
    cells = raw.ndim==4
    def tau(x):
        m,v,_,_ = encoder(x)
        return np.stack([m.mean(-1),v.mean(-1)+m.var(-1)],-1) if cells else np.stack([m,v],-1)
    t = tau(raw[fit])
    eq(a["test_time"],tau(raw[test]))
    days = a["days"]
    day = a["test_time"][...,0]*w["day_slope"]+w["day_intercept"]
    eq(a["day_prediction"],day)
    eq(scores["R6"]["days_mae"],group_macro(abs(day-days)))
    eq(scores["R6"]["adjacent_interval_mae"],group_macro(abs(np.diff(day)-np.diff(days))))
    if cells:
        m,v,_,_ = encoder(raw[test])
        eq(a["within_variance"],v.mean(-1))
        eq(a["between_variance"],m.var(-1))
        eq(a["test_time"][...,1],a["within_variance"]+a["between_variance"])
    source = np.concatenate([raw.mean(2),raw.var(2)],-1) if cells else raw
    eq(a["source"],source[test])

    def linear(design,response,query):
        center = design.mean(0)
        d = design-center
        gram = d@d.T + np.eye(len(d))
        coef = np.linalg.solve(gram,response-response.mean(0))
        return response.mean(0)+((query-center)@d.T)@coef

    count = 0
    for rr in ("R8","R9","R10"):
        for key, arms in scores[rr].items():
            if not isinstance(arms,dict) or not key.split("_")[0].isdigit():
                continue
            first,last,mode = key.split("_")
            start,finish = int(first),int(last)
            for arm, metrics in arms.items():
                predicted = source[test,start]
                ts = tau(raw[test,start])
                for stage in (range(start,finish) if mode=="roll" else [start]):
                    base,T = source[fit,stage],t[:,stage]
                    normalized = lambda v:((v-base.mean(0))/np.maximum(.05,base.std(0)))/np.sqrt(base.shape[-1])
                    D,Q = normalized(base),normalized(predicted)
                    if stage!=start:
                        ts = linear(D,T,Q) if cells else tau(predicted)
                    nonlinear = lambda v: (v-T.mean(0))/np.maximum(1e-5,T.std(0))/np.sqrt(2)
                    V,W = nonlinear(T),nonlinear(ts)
                    if arm=="perm":
                        V = V[np.random.default_rng(838+stage).permutation(len(V))]
                    if arm=="gate":
                        distances = cdist(D,D)
                        np.fill_diagonal(distances,np.inf)
                        radius = np.quantile(distances.min(1),.9)
                        V = V*(distances.min(1)<=radius)[:,None]
                        W = W*(cdist(Q,D).min(1)<=radius)[:,None]
                    if arm=="tau":
                        D,Q = V,W
                    elif arm!="rna":
                        D,Q = np.c_[D,.25*V],np.c_[Q,.25*W]
                    next_stage = stage+1 if mode=="roll" else finish
                    predicted = linear(D,target[fit,next_stage],Q)
                    if cells:
                        predicted[:,len(w["gene"]):] = predicted[:,len(w["gene"]):].clip(min=0)
                eq(a[key+"_"+arm],predicted)
                for obj,item in metrics.items():
                    inds = slice(0,len(w["gene"])) if obj=="mean" else slice(len(w["gene"]),None)
                    e = np.sqrt(np.mean((predicted[:,inds]-target[test,finish,inds])**2,axis=1))
                    eq(item["macro"],group_macro(e))
                    for grp in set(groups):
                        eq(item["by_group"][str(grp)],e[groups==grp].mean())
                count += 1
    out = {"forecasts_rederived":count,"stage_and_mask_scores":True,"original_split_and_truth":True}
    return out


if __name__=="__main__":
    scores = json.loads((HERE/"scores.json").read_text(encoding="utf8"))
    receipt = {name:check(name,s) for name,s in scores.items()}
    (HERE/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(receipt)
