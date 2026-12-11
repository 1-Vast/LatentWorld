"""Paired within-experiment uncertainty and fixed-head replacements for attribution."""
import json
from pathlib import Path
import sys
import numpy as np
import measure as m


def run(out):
    d=m.data(m.DATA)
    decisions=json.loads((out/"anchored.json").read_text())
    results={}
    for g in ("4","5","6"):
        a=np.load(out/f"experiment_{g}.npz");z=np.load(out/f"anchored_{g}.npz")
        test,tr=a["te"],a["tr"]; owner,donor=a["owner"],a["donor"]
        h,m1,y=d["obs"][test].transpose(1,0,2)
        pm=a["pred_mid"]; codes=a["codes"];media=d["media"][test]
        # Common intermediate level and common change estimated without the test experiment.
        common=[]; common_delta=[]
        for id in test:
            sub=tr[d["media"][tr]==d["media"][id]]
            if not len(sub):
                sub=tr
            w=m.weights(d["exp"][sub]);common.append(w@d["obs"][sub,1])
            common_delta.append(w@(d["obs"][sub,1]-d["obs"][sub,0]))
        common=np.stack(common); common_delta=np.stack(common_delta)
        def apply_from(arm, mid, own):
            setting=decisions[g]["selected"][arm]
            anc = h[own] if arm=="F" else mid
            if setting[0]=="persist":
                return anc
            pars={key:z[arm+key] for key in ("target","mu","scale","coef","kernel_mean","w","z")}
            flat=m.inputs(d,test[own],"F",mid,codes)
            norm=(flat-pars["mu"])/pars["scale"]
            if pars["kernel_mean"].size:
                kernel=np.exp(-m.cdist(norm,pars["z"],"sqeuclidean")/norm.shape[1])
                cm=pars["kernel_mean"];w=pars["w"]
                norm=kernel-cm-(kernel@w)[:,None]+cm@w
            return m.project(anc+pars["target"]+norm@pars["coef"])
        rows=np.arange(len(test))
        assert np.allclose(apply_from("D",m1,rows),z["D"])
        assert np.allclose(apply_from("F",pm,rows),z["F"])
        matched=np.unique(owner)
        mse=lambda p,i:m.mse(p,y[i])
        summaries={}
        for arm,mid in (("F",pm),("D",m1)):
            own=mse(z[arm],rows)
            base=mse(z["B"],rows)
            skip=apply_from(arm,m.project(h+common_delta),rows)
            neutral=apply_from(arm,common,rows)
            smid=m.project(h[owner]+mid[donor]-h[donor])
            swapped=mse(apply_from(arm,smid,owner),owner)
            sw=np.array([swapped[owner==i].mean() for i in matched])
            er=mse(apply_from(arm,mid[donor],owner),owner)
            sb=np.array([er[owner==i].mean() for i in matched])
            entries={"B_minus_this":(base-own,media),"common_minus_this":(mse(neutral,rows)-own,media),
                     "skip_specific_minus_this":(mse(skip,rows)-own,media),
                     "swap_displacement_minus_this":(sw-own[matched],media[matched]),
                     "whole_swap_minus_this":(sb-own[matched],media[matched])}
            r={}
            for name,(delta,groups) in entries.items():
                rng=np.random.default_rng(96117)
                strata=[np.flatnonzero(groups==j) for j in np.unique(groups)]
                ix=np.column_stack([rng.choice(idx,(3000,len(idx)),replace=True) for idx in strata])
                lo,hi=np.quantile(np.mean(delta[ix],axis=1),[.025,.975])
                r[name]=dict(gain=float(delta.mean()),low=float(lo),high=float(hi),wells=len(delta))
            summaries[arm]=r
        results[g]=summaries
    (out/"identity.json").write_text(json.dumps(results,indent=1))
    print(json.dumps(results["6"]))


if __name__=="__main__":
    run(Path(sys.argv[1]))
