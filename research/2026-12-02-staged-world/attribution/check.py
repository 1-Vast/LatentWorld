"""Rescore held-out rows and test whether one random comparison axis drives the conclusion."""
import json
import sys
import numpy as np
from run import HERE, PANEL, fit_predict, source_map


def raw_ridge(data, train, test, action, penalty):
    src, rna = data["source"], data["rna"]
    x = np.column_stack([src, data["conditions"]]) if action else src
    center = x[train].mean(0)
    scale = x[train].std(0).clip(min=.05)
    z = (x[train]-center)/scale
    delta = (rna-src)[train]
    b = np.linalg.solve(z.T@z+penalty*len(train)*np.eye(z.shape[1]),z.T@(delta-delta.mean(0)))
    return src[test]+delta.mean(0)+(x[test]-center)/scale@b


def error(y,p):
    return float(np.linalg.norm(y-p,axis=1).mean()/np.sqrt(y.shape[1]))


def main():
    results = json.loads((HERE/"scores.json").read_text())
    with np.load(PANEL,allow_pickle=False) as panel:
        data = {k:panel[k].astype(float) if panel[k].dtype.kind=="f" else panel[k] for k in panel}
    history,truth,drug = (data[k] for k in ("jerber","rna","drug"))
    names = np.unique(drug)
    grids = (0.03,0.1,0.3,1,3,10,30)
    controls = {}
    seeds = np.arange(20)
    with np.load(HERE/"predictions.npz",allow_pickle=False) as archive:
        for name in names:
            tr,te = np.flatnonzero(drug!=name),np.flatnonzero(drug==name)
            rec = results["records"][str(name)]
            for method in archive:
                assert abs(error(truth[te],archive[method][te])-rec["scores"][method]) < 1e-10
            parent, accepted = rec["rounds"][0]["value"],set()
            for i,r in enumerate(rec["rounds"][1:],1):
                assert i==r["i"] and sorted(accepted)==r["parent"]
                assert abs(np.mean(list(r["by"].values()))-r["value"])<1e-12
                assert r["accept"] == (r["value"]<parent-1e-12)
                if r["accept"]:
                    parent=r["value"]
                    accepted.add(i)
            assert sorted(accepted)==rec["selected"]
            extras = {}
            for action in (False,True):
                def inner(lam):
                    return np.mean([error(truth[q],raw_ridge(data,tr[drug[tr]!=v],q,action,lam))
                                    for v in np.unique(drug[tr]) for q in [tr[drug[tr]==v]]])
                lam = min(grids,key=inner)
                extras["direct_"+str(action)]=dict(penalty=lam,rmse=error(truth[te],raw_ridge(data,tr,te,action,lam)))
            values = []
            for seed in seeds:
                axis = np.linalg.qr(np.random.default_rng(seed).normal(size=(8,4)))[0]
                maps = {(0,False):(axis,*source_map(history,axis,accepted,False))}
                values.append(error(truth[te],fit_predict(data,tr,te,accepted,(0,1,1),maps)))
            controls[str(name)]=dict(axes=values,**extras)
    m = results["macro"]
    contrasts = {}
    for i,label in enumerate(("masked_representation","inherited_transition","structure")):
        deltas = []
        for key in m:
            if len(key)==3 and key[i]=="0":
                alt=key[:i]+"1"+key[i+1:]
                deltas.append(m[alt]-m[key])
        contrasts[label]=dict(conditional=deltas,mean=float(np.mean(deltas)))
    axis_results=np.mean([v["axes"] for v in controls.values()],axis=0)
    out=dict(n_rows=len(drug),outer_drugs=len(names),controls=controls,contrasts=contrasts,
             axis_macro=axis_results.tolist(),masked_better_than_random=int(sum(m["111"]<axis_results)),
             direct={k:float(np.mean([v["direct_"+str(k)]["rmse"] for v in controls.values()])) for k in (False,True)},
             accepted=[sum(i in v["selected"] for v in results["records"].values()) for i in range(1,11)])
    path=HERE/"checks.json"
    if "--write" in sys.argv:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(path.read_text())
        assert saved["accepted"]==out["accepted"] and saved["masked_better_than_random"]==out["masked_better_than_random"]
        np.testing.assert_allclose(saved["axis_macro"],out["axis_macro"],atol=1e-9,rtol=0)
        for drug_name,entry in controls.items():
            other=saved["controls"][drug_name]
            np.testing.assert_allclose(other["axes"],entry["axes"],atol=1e-9,rtol=0)
            for key in ("direct_False","direct_True"):
                assert entry[key]["penalty"]==other[key]["penalty"]
                assert abs(entry[key]["rmse"]-other[key]["rmse"])<1e-9
    print(out["accepted"],out["direct"],out["masked_better_than_random"],np.quantile(axis_results,[0,.5,1]),contrasts)


if __name__=="__main__":
    main()
