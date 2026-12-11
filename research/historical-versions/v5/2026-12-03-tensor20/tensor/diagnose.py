"""Frozen audits: an equal-search common response and a direct algebraic replay."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from operators import action_features, interaction, ridge_coef
from study import Fold, Model, SPECS, fitted, read, write


def fold_direct(f, model):
    raw=f.d["first"]
    xm=raw[f.train].mean(0);zm=f.z["measured"]
    zm_mean=zm[f.train].mean(0)
    coef=ridge_coef(raw[f.train]-xm,zm[f.train]-zm_mean,np.ones(len(f.train)),1.)
    h=np.vstack((zm_mean-xm@coef,coef))
    prefix=np.column_stack((np.ones(len(raw)),raw))[f.d["g"]]
    out=model.main.copy()
    for alpha,(beta,kind,scale,sub,support) in model.components:
        a=action_features(f.action,kind=="paircp")
        mapping=h[:,sub]*scale
        blocks=beta.reshape(mapping.shape[1],a.shape[1],-1)
        directcoef=np.einsum("fd,dao->fao",mapping,blocks)
        delta=interaction(prefix,a)@directcoef.reshape(-1,blocks.shape[-1])
        if support is not None:
            nuisance,basis=support
            # The support gate is a deterministic function of first and last protocol.
            tmp=np.einsum("nf,na,fd->nda",prefix,a,mapping).reshape(len(a),-1)-a@nuisance
            norm=(tmp**2).sum(1); supported=((tmp@basis.T)**2).sum(1)
            gate=np.divide(supported,norm,out=np.ones_like(norm),where=norm>1e-12)
            delta*=np.clip(gate,0,1)[:,None]
        out+=alpha*delta
    return out


def main(args):
    d=read(args);s=json.loads((args.out/"scores.json").read_text())
    trace=json.loads((args.out/"development.json").read_text())["folds"]
    fixed=[r for r in s["rows"]]
    extra=[];scales=np.linspace(0,1.4,15)
    equivalent=0.
    for g,h in itertools.combinations(d["branches"],2):
        train=[v for v in d["linked"] if v not in (g,h)]
        f=Fold(d,train)
        dev=[v for v in train if v in d["branches"]]
        folds=[Fold(d,[v for v in train if v!=k]) for k in dev]
        losses=[np.mean([u.error(scale*u.base,k) for k,u in zip(dev,folds)]) for scale in scales]
        scale=scales[int(np.argmin(losses))]
        model=fitted(f,"open",trace[f"{g}_{h}"]["open"])
        direct=fold_direct(f,model)
        selected=model.predict()
        cp_only=model.main.copy();no_cp=model.main.copy()
        for alpha,part in model.components:
            if part[1] in ("tucker","dense"):no_cp+=alpha*model.component(part,f.z["open"])
            else:cp_only+=alpha*model.component(part,f.z["open"])
        for v in (g,h):
            ix=d["ends"][v];equivalent=max(equivalent,float(np.max(abs(direct[ix]-selected[ix]))))
            extra.append(dict(held=int(v),partner=int(h if v==g else g),selected_scale=float(scale),
                        common_scale=f.error(scale*f.base,v),frozen_main_only=f.error(model.main,v),
                        only_cp_terms=f.error(cp_only,v),excluding_cp_terms=f.error(no_cp,v),
                        folded_direct=f.error(direct,v)))
    metrics=("common_scale","frozen_main_only","only_cp_terms","excluding_cp_terms","folded_direct")
    per={k:{str(v):float(np.mean([r[k] for r in extra if r["held"]==v])) for v in d["branches"]} for k in metrics}
    effects={}
    for base in ("zero","common","geomed","open_linear","direct","open_zero_state","open_swap","open_shuffle_train","common_scale"):
        comp=per[base] if base in per else s["prefix"][base]
        e=np.array([s["prefix"]["open"][str(v)]-comp[str(v)] for v in d["branches"]])
        effects[base]=dict(wins=int((e< -1e-9).sum()),ties=int((abs(e)<1e-9).sum()),
                           mean=float(e.mean()),by_prefix=e.tolist())
    coverage={}
    for method in ("zero","common","open","measured","direct"):
        coverage[method]={}
        for key in ("seen","unseen"):
            by={str(v):[r["scores"][method][key] for r in fixed if r["prefix"]==v and r["scores"][method][key] is not None] for v in d["branches"]}
            values=[np.mean(t) for t in by.values() if t]
            coverage[method][key]=dict(groups=len(values),rmse=float(np.mean(values)) if values else None)
    assert equivalent<1e-10,equivalent
    write(args.out/"diagnostics.json",dict(averages={k:float(np.mean(list(a.values()))) for k,a in per.items()},
          effects=effects,direct_max_abs=equivalent,prefix=per,coverage=coverage,
          seen=sum(r['seen'] for r in fixed),pair_appearances=sum(r['pairs'] for r in fixed),folds=extra))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("counts","annotation","out"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
