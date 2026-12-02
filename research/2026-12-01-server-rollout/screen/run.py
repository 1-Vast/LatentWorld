"""Cold-drug external functional-label evaluation. No test RNA at inference."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"dynamics"))
from successor import PCASuccessor


def linear(x,y,query,penalty=1):
    mu=x.mean(0)
    sd=x.std(0).clip(min=.05)
    a=(x-mu)/sd
    b=(query-mu)/sd
    target=y.mean(0)
    # Dual form keeps high-dimensional chemistry inexpensive.
    return b@a.T@np.linalg.solve(a@a.T+penalty*np.eye(len(a)),y-target)+target


def tanimoto(a,b):
    cross=a@b.T
    return cross/np.maximum(a.sum(1)[:,None]+b.sum(1)[None,:]-cross,1)


def ranking(truth,prediction):
    hit_count=max(1,int(np.ceil(len(truth)*.2)))
    hit_cutoff=np.sort(truth)[-hit_count]
    hit_weights=(truth>hit_cutoff).astype(float)
    boundary=truth==hit_cutoff
    hit_weights[boundary]=(hit_count-hit_weights.sum())/boundary.sum()
    k=min(3,len(truth))
    def inclusion(count):
        cutoff=np.sort(prediction)[-count]
        above=prediction>cutoff+1e-10
        tied=np.abs(prediction-cutoff)<=1e-10
        weights=above.astype(float)
        weights[tied]=(count-above.sum())/tied.sum()
        return weights
    first=inclusion(1)
    top=inclusion(k)
    return dict(top1=float(first@hit_weights),hit3=float(top@hit_weights/k),
                regret=float(truth.max()-first@truth),n=len(truth),
                truth_range=float(np.ptp(truth)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--genes",type=int,default=64)
    args=parser.parse_args()
    d=np.load(args.data,allow_pickle=False)
    drug=d["drug"].astype(str)
    cell=d["cell"].astype(str)
    source=d["source"].astype(float)
    rna=d["rna"].astype(float)
    activity=d["activity"].astype(float)
    # Fixed source-order slice, independent of functional or RNA outcomes.
    source=source[:,:args.genes]
    rna=rna[:,:args.genes]
    chemistry={r["drug"].lower():r for r in json.loads((HERE/"chemistry.json").read_text())}
    keep=np.array([name.lower() in chemistry for name in drug])
    drug,cell,source,rna,activity=[v[keep] for v in (drug,cell,source,rna,activity)]
    names=sorted(set(drug))
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=256)
    mapping={name:np.asarray(fpgen.GetFingerprintAsNumPy(Chem.MolFromSmiles(chemistry[name.lower()]["SMILES"])),dtype=float)
             for name in names}
    fp=np.stack([mapping[name] for name in drug])
    projection=np.random.default_rng(832).normal(size=(fp.shape[1],8))/np.sqrt(fp.shape[1])
    conditions=fp@projection
    # Fixed marker panel supplied by aggregate producer.
    predictions={arm:np.full(len(drug),np.nan) for arm in
                 ("chemical_krr","joint_krr","extra_trees","successor","rna_direct","shuffled_rna","mean_source","cell_average")}
    fold_records=[]
    # OOF predictions are exploratory across different trained drug pools.
    for held in names:
        tr=drug!=held
        te=~tr
        mu=source[tr].mean(0)
        sd=source[tr].std(0).clip(min=.05)
        z=(source-mu)/sd
        ks=np.exp(-((z[:,None,:]-z[None,:,:])**2).mean(-1)/2)
        kc=tanimoto(fp,fp)
        center=activity[tr].mean()
        predictions["cell_average"][te]=np.array([activity[tr&(cell==c)].mean() if np.any(tr&(cell==c)) else center for c in cell[te]])
        for arm,kernel in (("chemical_krr",kc),("joint_krr",kc*ks)):
            predictions[arm][te]=center+kernel[np.ix_(te,tr)]@np.linalg.solve(
                kernel[np.ix_(tr,tr)]+np.eye(tr.sum()),activity[tr]-center)
        trees=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=5,max_features=1.,random_state=832,n_jobs=1)
        trees.fit(np.column_stack([source[tr],fp[tr]]),activity[tr])
        predictions["extra_trees"][te]=trees.predict(np.column_stack([source[te],fp[te]]))
        # Functional readout uses training real RNA, and test forecast RNA only.
        successor=PCASuccessor.fit(source[tr],rna[tr],conditions[tr],rank=min(16,source.shape[1]),ridge=1.,shrink=.5)
        predicted=successor.step(source[te],conditions[te])
        direct=linear(np.column_stack([source[tr],conditions[tr]]),rna[tr],
                      np.column_stack([source[te],conditions[te]]))
        shuffled=rna[tr].copy()
        permutation=np.random.default_rng(832).permutation(len(shuffled))
        null=PCASuccessor.fit(source[tr],shuffled[permutation],conditions[tr],
                             rank=min(16,source.shape[1]),ridge=1.,shrink=.5)
        for arm,state in (("successor",predicted),("rna_direct",direct),
                          ("shuffled_rna",null.step(source[te],conditions[te])),
                          ("mean_source",np.broadcast_to(source[tr].mean(0),source[te].shape))):
            predictions[arm][te]=linear(rna[tr],activity[tr,None],state).ravel()
        fold_records.append(dict(held=held,train=int(tr.sum()),test=int(te.sum()),
            forecast_rmse=float(np.sqrt(np.mean((predicted-rna[te])**2)))))
    rows=[]
    for arm,prediction in predictions.items():
        for name in sorted(set(cell)):
            ids=np.flatnonzero(cell==name)
            if len(ids)<4:continue
            rows.append(dict(arm=arm,axis="within_cell",unit=name,**ranking(activity[ids],prediction[ids])))
        for name in names:
            ids=np.flatnonzero(drug==name)
            rows.append(dict(arm=arm,axis="within_drug",unit=name,**ranking(activity[ids],prediction[ids])))
    summary={axis:{arm:{metric:float(np.mean([r[metric] for r in rows if r["arm"]==arm and r["axis"]==axis]))
                       for metric in ("top1","hit3","regret")}
                   for arm in predictions} for axis in ("within_cell","within_drug")}
    result=dict(n_records=len(drug),drugs=names,n_cells=len(set(cell)),n_genes=source.shape[1],folds=fold_records,
                summary=summary,rows=rows,data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                caveat="Cross-drug activity rankings require commensurate functional-label scaling.")
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    np.savez_compressed(HERE/"predictions.npz",drug=drug,cell=cell,truth=activity,**predictions)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
