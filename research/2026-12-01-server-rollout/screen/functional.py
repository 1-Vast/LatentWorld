"""All 20 train-three/held-three comparisons on absolute PRISM HTS labels."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from run import PCASuccessor,linear,tanimoto

HERE=Path(__file__).resolve().parent


def expected_hits(scores,hits,k):
    cutoff=np.sort(scores)[-k]
    above=scores>cutoff+1e-10
    tied=np.abs(scores-cutoff)<=1e-10
    return float(hits[above].sum()+(k-above.sum())*hits[tied].mean())


def main():
    path=HERE/"functional.npz"
    d=np.load(path)
    source,rna,drug,cell=[d[name] for name in ("source","rna","drug","cell")]
    truth=-d["log2fc"]
    names=sorted(set(drug))
    chemistry={row["drug"]:row["SMILES"] for row in json.loads((HERE/"chemistry.json").read_text())}
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256)
    fp=np.stack([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(chemistry[name])) for name in drug]).astype(float)
    condition=fp@np.random.default_rng(832).normal(size=(256,8))/16
    all_rows=[]
    fold_receipts=[]
    saved_predictions=[]
    for fold,held in enumerate(itertools.combinations(names,3)):
        te=np.isin(drug,held)
        tr=~te
        z=(source-source[tr].mean(0))/source[tr].std(0).clip(min=.05)
        ks=np.exp(-((z[:,None]-z[None,:])**2).mean(-1)/2)
        kc=tanimoto(fp,fp)
        prediction={}
        for name,kernel in (("chemical_krr",kc),("joint_krr",kc*ks)):
            prediction[name]=truth[tr].mean()+kernel[np.ix_(te,tr)]@np.linalg.solve(
                kernel[np.ix_(tr,tr)]+np.eye(tr.sum()),truth[tr]-truth[tr].mean())
        trees=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=5,random_state=832,n_jobs=1)
        trees.fit(np.column_stack([source[tr],fp[tr]]),truth[tr])
        prediction["extra_trees"]=trees.predict(np.column_stack([source[te],fp[te]]))
        model=PCASuccessor.fit(source[tr],rna[tr],condition[tr],rank=16,ridge=1,shrink=.5)
        state=model.step(source[te],condition[te])
        null=PCASuccessor.fit(source[tr],rna[tr][np.random.default_rng(832).permutation(tr.sum())],
                              condition[tr],rank=16,ridge=1,shrink=.5)
        direct=linear(np.column_stack([source[tr],condition[tr]]),rna[tr],
                      np.column_stack([source[te],condition[te]]))
        for name,intermediate in (("successor",state),("rna_direct",direct),
                                  ("shuffled_rna",null.step(source[te],condition[te])),
                                  ("mean_source",np.broadcast_to(source[tr].mean(0),source[te].shape))):
            if name=="mean_source":
                constant=linear(rna[tr],truth[tr,None],source[tr].mean(0,keepdims=True)).item()
                prediction[name]=np.full(te.sum(),constant)
            else:
                prediction[name]=linear(rna[tr],truth[tr,None],intermediate).ravel()
        prediction["cell_average"]=np.array([truth[tr&(cell==c)].mean() if np.any(tr&(cell==c)) else truth[tr].mean() for c in cell[te]])
        saved_predictions.append(dict(fold=np.full(te.sum(),fold,dtype=int),drug=drug[te],cell=cell[te],
                                      log2fc=-truth[te],**prediction))
        test_ids=np.flatnonzero(te)
        scored=0
        for c in sorted(set(cell[te])):
            local=np.flatnonzero(cell[te]==c)
            if len(local)!=3:continue
            scored+=1
            actual=truth[test_ids[local]]
            hits=actual>=1
            for name,scores in prediction.items():
                values=scores[local]
                all_rows.append(dict(fold=fold,held=list(held),cell=str(c),arm=name,
                    hits_available=int(hits.sum()),discriminating=bool(hits.any() and not hits.all()),
                    hit1=expected_hits(values,hits,1),hit2=expected_hits(values,hits,2),
                    random1=float(hits.mean()),random2=float(2*hits.mean()),
                    oracle1=float(min(1,hits.sum())),oracle2=float(min(2,hits.sum()))))
        fold_receipts.append(dict(fold=fold,held=list(held),train=int(tr.sum()),test=int(te.sum()),candidate_groups=scored,
                                  rna_rmse=float(np.sqrt(np.mean((state-rna[te])**2)))))
    summary={}
    for subset in ("all","discriminating"):
        summary[subset]={}
        for arm in prediction:
            rows=[r for r in all_rows if r["arm"]==arm and (subset=="all" or r["discriminating"])]
            # Equal fold weight, then equal cell weight within fold.
            summary[subset][arm]={metric:float(np.mean([np.mean([r[metric] for r in rows if r["fold"]==fold])
                                     for fold in range(len(fold_receipts)) if any(r["fold"]==fold for r in rows)]))
                                 for metric in ("hit1","hit2","random1","random2","oracle1","oracle2")}
            summary[subset][arm]["groups"]=len(rows)
    result=dict(data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n_records=len(drug),drugs=names,
                n_folds=len(fold_receipts),functional_hit="measured log2FC<=-1",summary=summary,
                folds=fold_receipts,rows=all_rows)
    (HERE/"functional-results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    np.savez_compressed(HERE/"functional-predictions.npz",
                        **{key:np.concatenate([block[key] for block in saved_predictions])
                           for key in saved_predictions[0]})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
