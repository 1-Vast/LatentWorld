"""Separate exp2 ATAC challenge, registered after the main results. Never used to forecast RNA.

Freeze the main 96 genes and promoter map. On 12-16 to 16-20 h, compare actual
RNA changes in each held library to independently assayed exp2 promoter changes.
Use the component scales estimated from early data only, and compare to 1000
degree-stratified gene permutations. This tests directional association on the
measured interval; it is not prospective performance.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def prepare_panel():
    from scipy import sparse
    from acquire import ATAC, MB, fetch, matrix, unpack
    rec=[]
    for age in ["12-16","16-20"]:
        prefix="late_exp2_"+age
        u=ATAC.format(age).replace("exp1_","exp2_")
        for ext,size,end in [(".mtx",9*MB,"mtx.gz"),(".peaks",MB,"rows.txt.gz")]:
            rec.append(fetch((prefix+ext,u+end,size)))
    with np.load(HERE/"fly.npz") as f:
        genes=f["genes"]
        olddegree=f["degree"]
    ref={}
    for text in unpack("dm6.refgene").decode().splitlines():
        v=text.split("\t")
        ref.setdefault(v[12],set()).add((v[2],int(v[4]) if v[3]=="+" else int(v[5])-1))
    groups=[]
    for age in ["12-16","16-20"]:
        prefix="late_exp2_"+age
        lines=unpack(prefix+".peaks").decode().splitlines()
        assert lines==unpack("12-16.peaks").decode().splitlines()
        coords={}
        for i,peak in enumerate(lines):
            chrom,lo,hi=peak.rsplit("_",2)
            coords.setdefault(chrom,[]).append(((int(lo)+int(hi))//2,i))
        coords={k:np.array(sorted(v)) for k,v in coords.items()}
        rows=[];cols=[]
        for i,g in enumerate(genes):
            selected=set()
            for chrom,t in ref[g]:
                if chrom not in coords: continue
                v=coords[chrom]; l=np.searchsorted(v[:,0],t-2000); r=np.searchsorted(v[:,0],t+2000,side="right")
                selected.update(v[l:r,1].tolist())
            assert len(selected)==olddegree[i]
            rows.extend(selected);cols.extend([i]*len(selected))
        graph=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(lines),len(genes)))
        raw=matrix(prefix+".mtx",64)
        groups.append(np.log1p(1e4*(raw@graph).toarray()/np.maximum(1,raw.sum(1).A)))
    np.savez_compressed(HERE/"late.npz",a=np.stack(groups),genes=genes)
    (HERE/"late_sources.json").write_text(json.dumps(rec,indent=2))


def score():
    from experiment import permute
    from scipy.stats import spearmanr
    with np.load(HERE/"fly.npz") as f,np.load(HERE/"late.npz") as late:
        x,lib,age,degree,train_a=[f[k] for k in ["x","lib","age","degree","a"]]
        assert np.array_equal(late["genes"],f["genes"])
        a=late["a"]
        train=np.concatenate([x[(lib=="exp1")&(age==v)][:93] for v in f["ages"][:3]])
    delta=(a[1].mean(0)-a[0].mean(0))/np.maximum(.05,train_a.std((0,1)))
    output={}
    for g in ["exp3","exp10"]:
        x0=x[(lib==g)&(age=="12-16")];x1=x[(lib==g)&(age=="16-20")]
        dx=(x1.mean(0)-x0.mean(0))/np.maximum(.05,train.std(0))
        def cosine(v):
            return float(v@dx/np.linalg.norm(v)/np.linalg.norm(dx))
        val=cosine(delta)
        null=[cosine(delta[permute(degree,k+6321)]) for k in range(1000)]
        output[g]={"cosine":val,"spearman":float(spearmanr(dx,delta).statistic),
            "null_mean":float(np.mean(null)),"null_95pct":float(np.quantile(null,.95)),
            "permutations_ge":int(np.sum(np.asarray(null)>=val)),"rna_counts":[len(x0),len(x1)]}
    (HERE/"late_scores.json").write_text(json.dumps(output,indent=2))
    print(output)


if __name__=="__main__":
    prepare_panel() if sys.argv[1]=="prepare" else score()
