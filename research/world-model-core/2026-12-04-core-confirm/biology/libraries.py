"""Strict pairs and triples across distinct LARRY sequencing libraries."""
import csv
import gzip
import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import mmread

import forecast as fc
import triples as trp


def prepare():
    root=Path("/root/autodl-tmp/lcw_three_tests_20261202a")
    z=np.load(root/"larry.npz")
    mat=mmread(root/"larry-source/clone_matrix.mtx.gz").tocsc()
    with gzip.open(root/"larry-source/metadata.txt.gz","rt") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    labels=sorted({r["Cell type annotation"] for r in rows})
    for name,condition in (("full","full cocktail"),("Epo","Epo")):
        libs=sorted({r["Library"] for r in rows if r["Time point"]=="6" and r["Cytokine condition"]==condition})
        n=np.zeros((mat.shape[0],len(libs),len(labels)),int)
        for i,r in enumerate(rows):
            lo,hi=mat.indptr[i:i+2]
            if r["Library"] in libs and hi-lo==1:
                n[mat.indices[lo],libs.index(r["Library"]),labels.index(r["Cell type annotation"])]+=1
        n=n[z["clone"]]
        use=(z["count"][:,0]>0) & ((n.sum(2)>0).sum(1)>=2)
        ids=z["clone"][use].astype(str)
        y=[]
        y3=[]
        k=len(labels)
        for counts in n[use]:
            present=np.where(counts.sum(1)>0)[0]
            q=[counts[l]/counts[l].sum() for l in present]
            pair=np.mean([a[:,None]*b[None,:] for a,b in itertools.permutations(q,2)],axis=0)
            triple=np.zeros((k,k,k))
            if len(q)>=3:
                triple=np.mean([a[:,None,None]*b[None,:,None]*c[None,None,:] for a,b,c in itertools.permutations(q,3)],axis=0)
            y.append(pair)
            y3.append(triple)
        np.savez_compressed(name+".npz",x=z["x"][use,0],group=ids,split=z["split"][use],
                            y=y,triple=y3,counts=n[use],labels=np.array(labels),libs=np.array(libs))


def load(name):
    d=np.load(name+".npz")
    return d["x"],d["y"],d["split"],d["group"],d["labels"]


def target(name,groups):
    d=np.load(name+".npz")
    assert np.array_equal(d["group"],groups)
    return d["triple"]


if __name__=="__main__":
    root=Path("libraries")
    root.mkdir(exist_ok=True)
    os.chdir(root)
    prepare()
    fc.load=load
    trp.triples=target
    out={}
    for name in ("full","Epo"):
        out[name]=fc.evaluate(name)
        Path("scores.json").write_text(json.dumps(out,indent=2))
        print(name,"pair",out[name]["test"],out[name]["NLL"],flush=True)
    out={}
    for name in ("full","Epo"):
        out[name]=trp.evaluate(name)
        Path("triple-scores.json").write_text(json.dumps(out,indent=2))
        print(name,"three",out[name]["n_test"],out[name]["NLL"],flush=True)
