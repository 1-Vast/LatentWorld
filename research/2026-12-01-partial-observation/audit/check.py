"""Independent controls and diagnostics; only writes into audit."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT.parent/"2026-12-01-predictive-state"


def ridge(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(min=1e-6)
    a=(x-center)/scale
    # Augmented least squares, independently of the original normal solve.
    weights=np.linalg.lstsq(np.vstack([a,np.eye(a.shape[1])]),
                            np.vstack([y-y.mean(0),np.zeros((a.shape[1],y.shape[1]))]),rcond=None)[0]
    return lambda query:(query-center)/scale@weights+y.mean(0)


def main():
    d=np.load(OLD/"panel.npz")
    train=d["labels"]=="train"
    test=np.flatnonzero(d["labels"]=="test")
    x=d["draws"].mean(2).astype(float)
    y=d["means"]
    units=d["unit"][test]
    def score(pred):
        errors={str(u):float(np.sqrt(((pred[units==u]-y[test,2][units==u])**2).mean())) for u in np.unique(units)}
        return dict(units=errors,macro=float(np.mean(list(errors.values()))))
    tr=np.concatenate([x[train,t] for t in (0,1)])
    target=np.concatenate([x[train,t] for t in (1,2)])
    shared=ridge(tr,target)
    first=ridge(x[train,0],x[train,1])
    second=ridge(x[train,1],x[train,2])
    decoder=ridge(np.concatenate([x[train,t] for t in (1,2)]),
                  np.concatenate([y[train,t] for t in (1,2)]))
    a=shared(x[test,0])
    controls={
        "shared_with_readout":decoder(shared(a)),
        "shared_identity_readout":shared(a),
        "separate_with_readout":decoder(second(first(x[test,0]))),
        "separate_identity_readout":second(first(x[test,0])),
        "stage_D1D2_readout":decoder(np.broadcast_to(x[train,2].mean(0),x[test,0].shape)),
        "stage_D2_full_mean":np.broadcast_to(y[train,2].mean(0),x[test,0].shape),
        "direct_same_readout":decoder(ridge(x[train,0],x[train,2])(x[test,0])),
        "direct_full_mean":ridge(x[train,0],y[train,2])(x[test,0]),
        "restart_shared":decoder(shared(x[test,1])),
        "restart_separate":decoder(second(x[test,1])),
    }
    canvas={name:score(pred) for name,pred in controls.items()}
    original=json.loads((ROOT/"canvas/results.json").read_text())
    reference=next(r["macro"] for r in original["records"] if r["round"]==2 and r["arm"]=="mean_open")
    shared_difference=abs(canvas["shared_with_readout"]["macro"]-reference)
    unfamiliar=json.loads((ROOT/"unfamiliarity/results.json").read_text())
    archived=[np.load(OLD/f"predictions-{seed}.npz") for seed in (7,17,29)]
    generated=np.mean([a["probe_16_middle"].mean(1) for a in archived],axis=0)
    def diagnostic(reference,query):
        mu=reference.mean(0)
        sd=np.maximum(reference.std(0),.05)
        reference,query=(reference-mu)/sd,(query-mu)/sd
        # Covariance eigenvectors provide an independent PCA solver.
        eigenvalues,vectors=np.linalg.eigh(reference.T@reference)
        basis=vectors[:,np.argsort(eigenvalues)[-4:]]
        residual=query-query@basis@basis.T
        return np.sqrt((residual**2).mean(1)),cdist(query,reference).min(1)/np.sqrt(query.shape[1])
    diagnostic_differences=[]
    for name,stage,query in (("generated",1,generated),("measured",1,x[test,1]),("initial",0,x[test,0])):
        pca,nearest=diagnostic(x[train,stage],query)
        for i,row in enumerate(unfamiliar["cuomo"]["units"]):
            diagnostic_differences.extend([abs(pca[i]-row[name+"_pca"]),abs(nearest[i]-row[name+"_nearest"])])
    loo=[diagnostic(np.delete(x[train,1],i,axis=0),x[train,1][i:i+1])[0][0] for i in range(train.sum())]
    threshold=float(np.quantile(loo,.75))
    discrepancies=[]
    for name,curve in unfamiliar["cuomo"]["curves"].items():
        for unit,unit_curves in curve["experiments"].items():
            rows=[r for r in unfamiliar["cuomo"]["units"] if r["unit"]==unit]
            errors=np.array([r["restart_mse" if name.startswith("measured") else "endpoint_mse"] for r in rows])
            order=np.argsort([r[name] for r in rows],kind="stable")
            for count in (2,4,6):
                actual=np.sqrt(errors[order[:count]].mean())
                random=np.mean([np.sqrt(errors[list(sub)].mean()) for sub in itertools.combinations(range(len(rows)),count)])
                discrepancies.extend([abs(actual-unit_curves[str(count)]["risk"]),
                                      abs(random-unit_curves[str(count)]["random"])])
    with np.load(OLD/"transfer/aggregate.npz") as a:
        source,target,dose,drug,repeat=[a[k].astype(float) for k in ("source","target","dose","drug","repeat")]
    drug_differences=[]
    for held in np.unique(drug):
        for rep in np.unique(repeat):
            tr=(drug!=held)&(repeat!=rep)
            te=(drug==held)&(repeat==rep)
            mean=source[tr].mean(0)
            scale=np.maximum(source[tr].std(0),.05)
            z=(source-mean)/scale
            log=np.log(dose)
            log=(log-log[tr].mean())/log[tr].std()
            nuisance=np.column_stack([np.ones(len(dose)),log])
            design=np.column_stack([nuisance[tr],z[tr]])
            penalty=np.column_stack([np.zeros((z.shape[1],2)),np.eye(z.shape[1])*np.sqrt(tr.sum())])
            response=(target[tr]-source[tr])/scale
            weights=np.linalg.lstsq(np.vstack([design,penalty]),
                                   np.vstack([response,np.zeros((z.shape[1],z.shape[1]))]),rcond=None)[0]
            pred=np.column_stack([nuisance[te],z[te]])@weights*scale
            errors=np.sqrt(((pred-(target[te]-source[te]))**2).mean(1))
            old={r["row"]:r for r in unfamiliar["sciplex3"]["wells"]}
            for row,error in zip(np.flatnonzero(te),errors):
                drug_differences.append(abs(float(error)-old[int(row)]["rmse"]))
    selective={}
    for name,scores in unfamiliar["sciplex3"]["scores"].items():
        selected=[]
        for held in np.unique(drug):
            rows=[r for r in unfamiliar["sciplex3"]["wells"] if r["drug"]==int(held)]
            values=np.array([r[name] for r in rows])
            errors=np.array([r["rmse"] for r in rows])
            ranks=np.sort(np.unique(values))
            remaining=len(rows)//2
            total=0.
            for value in ranks:
                matched=values==value
                use=min(remaining,int(matched.sum()))
                total+=use*errors[matched].mean()
                remaining-=use
                if remaining==0:break
            selected.append(total/(len(rows)//2))
        selective[name]=dict(actual=float(np.mean(selected)),saved=scores["risk50"],
                             difference=abs(float(np.mean(selected))-scores["risk50"]))
    result=dict(canvas=canvas,shared_reference_difference=shared_difference,
                diagnostic_covariance_eigen_max_difference=max(diagnostic_differences),
                loo_threshold_difference=abs(threshold-unfamiliar["cuomo"]["fallback"]["training_loo_threshold"]),
                unfamiliarity_selective_max_difference=max(discrepancies),
                drug_augmented_lstsq_max_difference=max(drug_differences),drug_selective=selective)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
