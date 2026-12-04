"""Original barcodes, clone-level targets, mixed-clone controls, and direct scores."""
from collections import Counter, defaultdict
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import forecast as fc


def original(name, groups, labels):
    ix={g:i for i,g in enumerate(groups)}
    cl={c:i for i,c in enumerate(labels)}
    n=np.zeros((len(groups),2,len(labels)),int)
    if name=="CellTag":
        root=Path("/root/autodl-tmp/lcw_origin_information50_20261203/raw")
        with (root/"clone_map.csv").open() as f:
            rows=list(csv.DictReader(f))
        owners=defaultdict(set)
        for r in rows:
            owners[r["cell.bc"]].add(r["clone.id"])
        unique={r["cell.bc"]:r for r in rows if len(owners[r["cell.bc"]])==1}
        for b,r in unique.items():
            g=r["clone.id"]
            if g in ix and r["day"]=="d5" and r["assay"]=="rna":
                n[ix[g],int(b.split("-")[0][-1])-1,cl[r["cell_type2"]]]+=1
    else:
        root=Path("/root/autodl-tmp/lcw_three_tests_20261202a/larry-source")
        mat=mmread(root/"clone_matrix.mtx.gz").tocsc()
        with gzip.open(root/"metadata.txt.gz","rt") as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        for i,r in enumerate(rows):
            if r["Time point"] not in ("6","6.0") or r["Cytokine condition"]!=name:
                continue
            lo,hi=mat.indptr[i:i+2]
            if hi-lo==1 and str(mat.indices[lo]) in ix:
                n[ix[str(mat.indices[lo])],0,cl[r["Cell type annotation"]]]+=1
    return n


def observed(n, split_culture):
    k=n.shape[-1]
    C=[]
    D=[]
    for a,b in n:
        sets=((a,b),(b,a)) if split_culture else ((a,a),)
        c=np.zeros((k,k))
        d=np.zeros((k,k,k))
        for left,right in sets:
            for i,j in itertools.product(range(k),repeat=2):
                c[i,j]+=left[i]*(right[j]-(int(i==j) if not split_culture else 0))
            if left.sum()<2 or (not split_culture and left.sum()<3):
                continue
            v=np.zeros_like(d)
            for i,j,h in itertools.product(range(k),repeat=3):
                v[i,j,h]=left[i]*(left[j]-int(i==j))*(right[h]-(int(i==h)+int(j==h) if not split_culture else 0))
            d+=sum(v.transpose(order) for order in itertools.permutations((0,1,2)))/(6*v.sum())
        C.append(c/c.sum())
        D.append(d/max(d.sum(),1))
    return np.stack(C),np.stack(D)


def run(name):
    p2=np.load(name+"-pred.npz")
    p3=np.load(name+"-triple.npz")
    n=original(name,p2["group"],p2["classes"])
    y2,y3=observed(n,name=="CellTag")
    ix={g:i for i,g in enumerate(p2["group"])}
    diff3=float(abs(y3[[ix[g] for g in p3["group"]]]-p3["y"]).max())
    diff2=float(abs(y2-p2["y"]).max())
    assert max(diff2,diff3)<1e-12
    Q=p2["balanced fate cloud"]
    P=p2["p"]
    delta_true=fc.loss(y2,Q)-fc.loss(y2,p2["independent"])
    k=n.shape[2]
    if name=="CellTag":
        a=n[:,0]/n[:,0].sum(1,keepdims=True)
        b=n[:,1]/n[:,1].sum(1,keepdims=True)
    else:
        a=y2.sum(2)
        b=a
    distance=cdist(np.sqrt(P),np.sqrt(P),"sqeuclidean")
    np.fill_diagonal(distance,1e6)
    _,nn=linear_sum_assignment(distance)
    assert not (nn==np.arange(len(nn))).any()
    def score(order):
        mix=a[:,:,None]*b[order,None,:]
        mix=(mix+mix.transpose(0,2,1))/2
        return float((fc.loss(mix,Q)-fc.loss(mix,p2["independent"])).mean())
    rand=np.mean([score(np.roll(np.arange(len(n)),i)) for i in range(1,len(n))])
    saved=json.loads(Path("scores.json").read_text())[name]["NLL"]
    max_score=max(abs(float(fc.loss(y2,p2[key]).mean())-val) for key,val in saved.items())
    assert max_score<1e-10
    return {"raw_pair_max_error":diff2,"raw_triple_max_error":diff3,"score_max_error":max_score,
            "true_cloud_minus_ind":float(delta_true.mean()),"nearest_different_clone_minus_ind":score(nn),
            "uniform_different_clone_minus_ind":float(rand),"true_same_fate":float(np.trace(y2,axis1=1,axis2=2).mean()),
            "pred_same_fate":float(np.trace(Q,axis1=1,axis2=2).mean()),"ind_same_fate":float(np.square(P).sum(1).mean())}


if __name__=="__main__":
    out={n:run(n) for n in ("M-csf","G-csf","CellTag")}
    Path("verification.json").write_text(json.dumps(out,indent=2))
