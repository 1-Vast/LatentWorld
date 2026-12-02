"""Fixed R10 audit of adding the conditional displacement outside source PCA."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

from functional import expected_hits
from run import PCASuccessor,linear

HERE=Path(__file__).resolve().parent


def main():
    path=HERE/"functional.npz"
    d=np.load(path)
    source,rna,drug,cell=[d[name] for name in ("source","rna","drug","cell")]
    truth=-d["log2fc"]
    names=sorted(set(drug))
    chemistry={r["drug"]:r["SMILES"] for r in json.loads((HERE/"chemistry.json").read_text())}
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256)
    fp=np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(chemistry[name])) for name in drug]).astype(float)
    condition=fp@np.random.default_rng(832).normal(size=(256,8))/16
    saved=[]
    folds=[]
    rows=[]
    for fold,held in enumerate(itertools.combinations(names,3)):
        test=np.isin(drug,held)
        train=~test
        model=PCASuccessor.fit(source[train],rna[train],condition[train],rank=16,ridge=1,shrink=.5)
        original=model.step(source[test],condition[test])
        design=np.column_stack([np.ones(train.sum()),condition[train]])
        query=np.column_stack([np.ones(test.sum()),condition[test]])
        mean_delta=query@np.linalg.pinv(design)@(rna[train]-source[train])
        outside=mean_delta-(mean_delta@model.basis)@model.basis.T
        states={"original":original,"complement":original+outside}
        predictions={name:linear(rna[train],truth[train,None],state).ravel()
                     for name,state in states.items()}
        saved.append(dict(fold=np.full(test.sum(),fold),drug=drug[test],cell=cell[test],
                          log2fc=-truth[test],**predictions))
        folds.append(dict(fold=fold,held=list(held),train=int(train.sum()),test=int(test.sum()),
                          rna_rmse={name:float(np.sqrt(np.mean((state-rna[test])**2)))
                                    for name,state in states.items()},
                          complement_rms=float(np.sqrt(np.mean(outside**2)))))
        for c in sorted(set(cell[test])):
            indices=np.flatnonzero(cell[test]==c)
            if len(indices)!=3:continue
            hits=truth[test][indices]>=1
            for name,prediction in predictions.items():
                rows.append(dict(fold=fold,cell=str(c),arm=name,
                    discriminating=bool(hits.any() and not hits.all()),
                    hit1=expected_hits(prediction[indices],hits,1),
                    hit2=expected_hits(prediction[indices],hits,2),
                    random1=float(hits.mean()),random2=float(2*hits.mean())))
    summary={}
    for subset in ("all","discriminating"):
        summary[subset]={}
        for arm in states:
            selected=[r for r in rows if r["arm"]==arm and (subset=="all" or r["discriminating"])]
            summary[subset][arm]={metric:float(np.mean([
                np.mean([r[metric] for r in selected if r["fold"]==fold])
                for fold in range(len(folds)) if any(r["fold"]==fold for r in selected)]))
                for metric in ("hit1","hit2","random1","random2")}
    result=dict(parameters=dict(rank=16,ridge=1,shrink=.5),data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                summary=summary,folds=folds,rows=rows,
                macro_rna_rmse={arm:float(np.mean([f["rna_rmse"][arm] for f in folds])) for arm in states})
    (HERE/"complement-results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    np.savez_compressed(HERE/"complement-predictions.npz",
                        **{key:np.concatenate([s[key] for s in saved]) for key in saved[0]})
    print(json.dumps({key:result[key] for key in ("summary","macro_rna_rmse")},indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
