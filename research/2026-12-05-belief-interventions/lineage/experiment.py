"""Cross-time conditional prediction with one newly observed sister from a shared lineage."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

SOURCE = Path("/root/autodl-tmp/lcw_nested_lineage.ON2f0ui3")
sys.path.insert(0, str(SOURCE))
from nested import extract, folds, kernel, softweights, weights


def conditional(j):
    return j / j.sum(axis=2, keepdims=True)


def classifier(x, start_tr, start_te, source_freq, target_freq, votes, penalty):
    training = x[start_tr]
    idx = np.argsort(training.var(0))[-64:]
    center = training[:, idx].mean(0)
    std = training[:, idx].std(0).clip(.05)
    z = (training[:, idx] - center) / std
    _, _, axes = np.linalg.svd(z, full_matrices=False)
    tr = z @ axes[:4].T
    scale = tr.std(0).clip(.05)
    def design(raw):
        rows = []
        for u in raw / scale:
            for cat in np.eye(3):
                rows.append(np.r_[1., u, cat, (cat[:, None] * u).ravel()])
        return np.stack(rows)
    A = design(tr)
    B = design(((x[start_te][:, idx] - center) / std) @ axes[:4].T)
    Y = np.repeat(target_freq, 3, axis=0)
    sample_weights = (source_freq * votes[:, None]).ravel()
    def objective(flat):
        coef = flat.reshape(A.shape[1], 3)
        logits = A @ coef
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        cost = -np.sum(Y * logp * sample_weights[:, None]) + .5 * penalty * np.sum(coef[1:] ** 2)
        grad = A.T @ ((np.exp(logp) - Y) * sample_weights[:, None])
        grad[1:] += penalty * coef[1:]
        return cost, grad.ravel()
    result = minimize(objective, np.zeros(A.shape[1]*3), method="L-BFGS-B", jac=True,
                      options={"maxiter":500, "ftol":1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return softmax(B @ result.x.reshape(A.shape[1], 3),axis=1).reshape(-1,3,3)


def basis(d, tr, te):
    x, m, a, b, p = (d[k] for k in ("x","m","a","b","p"))
    votes = weights(p[tr])
    init = softweights(kernel(x,tr,te,.6), votes)
    bridge = softweights(kernel(m,tr,tr,.6), votes)
    belief = init @ bridge
    mean_a = (votes @ a[tr] + .005/3)/1.005
    mean_b = (votes @ b[tr] + .005/3)/1.005
    ans = {}
    max_identity_error = 0.
    for shrink in (.02,.25,.75):
        ea = (1-shrink)*a[tr]+shrink*mean_a
        eb = (1-shrink)*b[tr]+shrink*mean_b
        shared = (ea+eb)/2
        for name, w, u, v in [
            ("persistent", belief, ea, eb), ("direct table", init, ea, eb),
            ("shared random effect", init, shared, shared)]:
            j = np.einsum("ik,kc,kd->icd",w,u,v)
            forward, backward = conditional(j), conditional(j.transpose(0,2,1))
            for side, q in [("forward",forward),("backward",backward)]:
                ans.setdefault((name,side),[]).append(q)
            if name=="persistent":
                for side, left, right, q in [("forward",u,v,forward),("backward",v,u,backward)]:
                    posterior = w[:,None,:] * left.T[None,:,:]
                    posterior /= posterior.sum(2,keepdims=True)
                    max_identity_error=max(max_identity_error,float(np.max(abs(posterior @ right-q))))
                    prior = np.broadcast_to((w@right)[:,None,:], q.shape)
                    ans.setdefault(("no observation",side),[]).append(prior)
    for penalty in (.005,.05,.5):
        for side, u,v in [("forward",a,b),("backward",b,a)]:
            ans.setdefault(("direct classifier",side),[]).append(classifier(x,tr,te,u[tr],v[tr],votes,penalty))
    return ans, max_identity_error


def loss(q,u,v):
    return -np.einsum("ic,id,icd->i",u,v,np.log(q.clip(1e-15)))


def run(days,name):
    d=extract(days)
    p,child=d["p"],d["c"]
    a,b=d["a"],d["b"]
    ix=np.arange(len(p)); fs=folds(p); full={}; error=0.; leak=0.
    for fold in np.unique(fs):
        tr=ix[fs!=fold]; te=ix[fs==fold]; dev={}
        for f in np.unique(fs[tr]):
            val=tr[fs[tr]==f]; bas=tr[fs[tr]!=f]
            models,_=basis(d,bas,val)
            for (k,side), qs in models.items():
                u,v=(a,b) if side=="forward" else (b,a)
                scores=[weights(p[val]) @ loss(q,u[val],v[val]) for q in qs]
                dev[k,side]=dev.get((k,side), np.zeros(len(qs))) + np.array(scores)*len(set(p[val]))
        trained,e=basis(d,tr,te); error=max(error,e)
        altered=dict(d)
        for field in ("a","b","m"):
            altered[field]=d[field].copy(); altered[field][te]=np.roll(d[field][te],1,axis=1)
        perturbed,_=basis(altered,tr,te)
        for key, qs in trained.items():
            for l,r in zip(qs,perturbed[key]): leak=max(leak,float(abs(l-r).max()))
            best=int(np.argmin(dev[key]))
            full.setdefault(key,np.zeros((len(ix),3,3)))[te]=qs[best]
            if key[0]=="persistent":
                full.setdefault(("skip same fit",key[1]),np.zeros((len(ix),3,3)))[te]=trained["no observation",key[1]][best]
        # Smoothing must reuse the parameters actually frozen for prediction.
        forward_index = int(np.argmin(dev["persistent","forward"]))
        full.setdefault(("forward fit posterior","backward"),np.zeros((len(ix),3,3)))[te]=trained["persistent","backward"][forward_index]
        full.setdefault(("skip forward fit","backward"),np.zeros((len(ix),3,3)))[te]=trained["no observation","backward"][forward_index]
    masks={"all":np.ones(len(ix),bool),"sisters":np.array([(p==g).sum()>1 for g in p])}
    output={}; archived={}; rng=np.random.default_rng(1807)
    for side,(u,v) in {"forward":(a,b),"backward":(b,a)}.items():
        cond=full["persistent",side]
        scores={k:loss(q,u,v) for (k,s),q in full.items() if s==side}
        swap_other=np.stack([weights(p[(fs==fs[i])&(p!=p[i])]) @ u[(fs==fs[i])&(p!=p[i])] for i in ix])
        scores["other ancestor observation"]=loss(cond,swap_other,v)
        sib=masks["sisters"]; swap_sib=u.copy()
        for i in ix[sib]: swap_sib[i]=u[(p==p[i])&(ix!=i)].mean(0)
        scores["other child of same ancestor"]=np.where(sib,loss(cond,swap_sib,v),np.nan)
        output[side]={}
        for label,mask in masks.items():
            roots=sorted(set(p[mask]))
            bt=rng.integers(len(roots),size=(5000,len(roots)))
            out={}
            for k,arr in scores.items():
                if not np.isfinite(arr[mask]).all():continue
                vals=np.array([arr[p==g].mean() for g in roots]); own=np.array([scores["persistent"][p==g].mean() for g in roots])
                delta=own-vals
                out[k]=dict(nll=float(vals.mean()),delta=float(delta.mean()),paired_bootstrap=np.quantile(delta[bt].mean(1),[.025,.975]).tolist())
            output[side][label]=dict(ancestors=len(roots),children=int(mask.sum()),models=out)
        for k,arr in scores.items(): archived[f"{side}/{k}/loss"]=arr
    archived.update({k+"/"+side:q for (k,side),q in full.items()});archived.update(parent=p,child=child,fold=fs,a=a,b=b)
    np.savez_compressed(name+"-forecasts.npz",**archived)
    return dict(days=days,genes=d["n_genes"],cell_counts=d["counts"].sum(0).tolist(),
                max_posterior_vs_direct_ratio_error=error,max_leaveout_target_corruption_change=leak,result=output)


if __name__=="__main__":
    result={k:run(v,k) for k,v in {"late":[12,15,21,28],"early":[9,12,15,21]}.items()}
    result["raw_sha256"]=hashlib.sha256(Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy/data.h5ad").read_bytes()).hexdigest()
    Path("results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
