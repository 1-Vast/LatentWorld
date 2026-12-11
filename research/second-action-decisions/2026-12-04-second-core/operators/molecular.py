"""Fit mechanism-local edits to a common RNA transition and audit matched alternatives."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "drug"))
import continuation as previous


AXIS = Path("/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz")
META = Path("/root/autodl-tmp/lcw_stage2_drug30_20261203.yqwShz/moa-schema.npz")
RULES = {
    "Cell cycle regulation": ["HALLMARK_G2M_CHECKPOINT","HALLMARK_MITOTIC_SPINDLE","HALLMARK_E2F_TARGETS"],
    "DNA damage & DNA repair": ["HALLMARK_DNA_REPAIR","HALLMARK_P53_PATHWAY"],
    "Epigenetic regulation": ["REACTOME_CHROMATIN_MODIFYING_ENZYMES"],
    "Histone deacetylation": ["REACTOME_HDACS_DEACETYLATE_HISTONES"],
    "DNA methylation": ["REACTOME_DNA_METHYLATION"],
    "HIF signaling": ["HALLMARK_HYPOXIA"],
    "JAK/STAT signaling": ["HALLMARK_IL6_JAK_STAT3_SIGNALING","HALLMARK_IL2_STAT5_SIGNALING"],
    "Focal adhesion signaling": ["HALLMARK_APICAL_JUNCTION"],
    "Apoptotic regulation": ["HALLMARK_APOPTOSIS"],
    "Antioxidant": ["HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY"],
}
CONFIGS = [(tau, ridge) for tau in (12.,48.,120.) for ridge in (.03,.3,3.)]


def programs():
    local = Path(__file__).resolve().parent
    exprfile = local.parent/"drug"/"continuation-axis.npz"
    x,a,ref,m,y,drug,dose,rep = previous.prepare(exprfile)
    w = np.load(AXIS)
    symbols = w["symbols"][w["observed"]]
    assert np.array_equal(w["genes"][w["observed"]],np.load(exprfile)["genes"])
    source = np.load(previous.old)
    query = source["pairs"][:,0]
    assert np.all(source["h"][query]==24) and np.all(source["h"][source["pairs"][:,1]]==72)
    metadata = np.load(META)
    terms = np.array([s.split(":",1)[1] for s in metadata["axis"]])
    gmt = {}
    files = {}
    for name in ("hallmark","reactome"):
        raw = (local/(name+".gmt")).read_bytes()
        assert raw.endswith(b"\n") and len(raw.splitlines()) >= (50 if name=="hallmark" else 1500)
        files[name]=hashlib.sha256(raw).hexdigest()
        for line in raw.decode().splitlines():
            label, _, *genes = line.split("\t")
            gmt[label] = genes
    names = sorted(set(sum(RULES.values(), [])))
    assert set(names)<=gmt.keys()
    n = {name:int(np.isin(symbols,gmt[name]).sum()) for name in names}
    kept = [k for k in names if n[k]>=4]
    U = np.stack([np.isin(symbols,gmt[k])/np.sqrt(n[k]) for k in kept],axis=1)
    gate = np.zeros((len(drug),len(kept)))
    for term, nameset in RULES.items():
        active = np.any(source["mo"][query][:,terms==term]>0,axis=1)
        for name in nameset:
            if name in kept:
                gate[active,kept.index(name)] = 1.
    return (x,a,ref,m,y,drug,dose,rep),U,gate,dict(measured=n,retained=kept,resources=files,
                    drugs_with_supported_edit=len(np.unique(drug[gate.any(1)])),origins=len(np.unique(x,axis=0)))


def cases(gate):
    result = {"aligned":gate, "none":gate*0, "dense":np.ones_like(gate)}
    for seed in range(8):
        rng = np.random.default_rng(8500+seed)
        # Derangement preserves each drug's connection count and each programme
        # class's overlap. A given drug receives the same reassignment in both stages.
        order = rng.permutation(gate.shape[1])
        shuffle = order.copy()
        shuffle[order] = np.roll(order,1)
        result[f"mismatch{seed}"] = gate[:,shuffle]
    return result


def gram(x, q):
    scale = max(1e-12, np.square(x).sum(1).mean())
    return x@x.T/scale, q@x.T/scale


def kernel(d,t,v):
    x,a,ref,*_ = d
    qa, ra = gram(a[t],a[v])
    qp, rp = gram(ref[t],ref[v])
    qx, rx = gram(x[t]-x[t].mean(0),x[v]-x[t].mean(0))
    q, r = (qa+qp)/2,(ra+rp)/2
    # A smooth quadratic action kernel has access to all chemical, annotation,
    # and reference features. Norms for unseen queries use the training scale.
    nv = .5*(np.square(a[v]).sum(1)/max(np.square(a[t]).sum(1).mean(),1e-12)
              + np.square(ref[v]).sum(1)/max(np.square(ref[t]).sum(1).mean(),1e-12))
    nt = np.sqrt(np.maximum(q.diagonal(),1e-10))
    q2 = q*q/(nt[:,None]*nt[None,:])
    r2 = r*r/(np.sqrt(np.maximum(nv,1e-10))[:,None]*nt[None,:])
    return q*(1+qx)+q2, r*(1+rx)+r2, r+r2


def predictions(d,U,gates,t,v,tau,ridge,diagnose=False):
    _,_,_,m,y,drug,dose,rep=d
    K,Q,common=kernel(d,t,v)
    linear=cho_solve(cho_factor(K+ridge*np.eye(len(t))),y[t])
    yield "direct", Q@linear
    h1,h2=1.-np.exp(-np.array([24.,48.])/tau)
    h = np.repeat([h1,h2],len(t))
    scale=max(1e-12,np.square(m[t]).sum(1).mean())
    km = m[t]@m[t].T/scale
    joint = np.block([[K,K],[K,K+km]])*h[:,None]*h[None,:]
    factor = cho_factor(joint+ridge*np.eye(len(joint)))
    target = np.concatenate([m[t],y[t]-(1-h2)*m[t]])
    MinvY = cho_solve(factor,target)
    inner = U.T@U
    for tag,gate in gates.items():
        mid_features=(m[t]@U)*gate[t]
        B=np.concatenate([np.zeros_like(mid_features),h2*mid_features])
        MinvB=cho_solve(factor,B)
        H=(B.T@MinvB)*inner
        rhs=(B*(MinvY@U)).sum(0)
        beta=np.linalg.solve(H+np.eye(len(rhs))*ridge,rhs)
        coef=MinvY-(MinvB*beta)@U.T
        w=(h[:,None]*coef).reshape(2,len(t),-1)
        baseline=Q@w.sum(0)
        def update(state, gate_eval):
            shared=(state@m[t].T/scale)@w[1]
            edit=((state@U)*gate_eval*beta)@U.T
            return (1-h2)*state+h2*(baseline+shared+edit)
        first=h1*baseline
        yield tag,update(first,gate[v])
        if diagnose and tag=="aligned":
            common_mid=h1*(common@w.sum(0))
            yield "skip",update(common_mid,gate[v])
            yield "measured",update(m[v],gate[v])
            peers=[]
            for i in v:
                same=(drug[v]==drug[i])&(dose[v]==dose[i])&(rep[v]!=rep[i])
                choices=np.flatnonzero(same)
                peers.append(choices[0] if len(choices)==1 else -1)
            valid=np.array(peers)>=0
            exchanged=common_mid+(first-common_mid)[np.maximum(peers,0)]
            swapped=update(exchanged,gate[v])
            swapped[~valid]=np.nan
            yield "swap",swapped


def unit_errors(y,hat,group):
    err=np.sqrt(np.mean((y-hat)**2,axis=1))
    return {g:float(np.mean(err[group==g])) for g in np.unique(group) if np.isfinite(err[group==g]).all()}


def run():
    d,U,gate,report=programs()
    gates=cases(gate)
    g=d[5]; y=d[4]
    out, archive, configs, subset = {}, {}, [], {}
    for fold,(train,test) in enumerate(previous.folds(g)):
        table={k:[] for k in [*gates,"direct"]}
        for tau,ridge in CONFIGS:
            by={k:[] for k in table}
            for a,b in previous.folds(g[train]):
                for k,z in predictions(d,U,gates,train[a],train[b],tau,ridge):
                    by[k].extend(unit_errors(y[train[b]],z,g[train[b]]).values())
            for k in table:
                table[k].append(np.mean(by[k]))
        preferred={k:CONFIGS[np.argmin(v)] for k,v in table.items()}
        configs.append(preferred)
        pred={}
        for tau,ridge in set(preferred.values()):
            for k,z in predictions(d,U,gates,train,test,tau,ridge,True):
                if (tau,ridge)==preferred.get(k,preferred["aligned"]):
                    pred[k]=z
        archive[f"{fold}/truth"]=y[test]
        archive[f"{fold}/drug"]=g[test]
        for k,z in pred.items():
            archive[f"{fold}/{k}"]=z
            out.setdefault(k,{}).update(unit_errors(y[test],z,g[test]))
            valid=np.isfinite(pred["swap"]).all(1)
            subset.setdefault(k,{}).update(unit_errors(y[test][valid],z[valid],g[test][valid]))
    means=lambda tab:{k:np.mean(list(v.values())) for k,v in tab.items() if v}
    rng=np.random.default_rng(2247)
    contrasts={}
    for k in ("none","direct","dense","mismatch0","skip"):
        ids=sorted(out["aligned"])
        diff=np.array([out["aligned"][i]-out[k][i] for i in ids])
        contrasts[k]=dict(mean=diff.mean(),wins=int(sum(diff<0)),
                  interval=np.quantile(rng.choice(diff,(6000,len(ids))).mean(1),[.025,.975]).tolist())
    report.update(chemicals=len(np.unique(g)),paths=len(g),scores=means(out),matched=means(subset),
                  configs=configs, contrasts=contrasts, per_drug=out)
    np.savez_compressed("molecular-predictions.npz",**archive)
    Path("molecular.json").write_text(json.dumps(report,indent=2))
    print(report["scores"],flush=True)


if __name__=="__main__":
    run()
