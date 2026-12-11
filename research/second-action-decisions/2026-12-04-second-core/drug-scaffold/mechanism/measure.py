"""Recover formal-panel K562 responses and whole-transcriptome cycle scores from the same physical samples."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix

BASE=Path("/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug")
RAW=Path("/root/autodl-tmp/datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad")

def read(g):
    if isinstance(g,h5py.Dataset):return g.asstr()[:]
    return g["categories"].asstr()[:][g["codes"][:]]

def main():
    w=np.load("../sci-wells-2048.npz");labels=w["labels"];cells=w["row_to_well"];ctrl=w["is_control"]
    mol=json.loads((BASE/"chemistry.json").read_text());mapname={row["sciplex"]:row["key"] for row in mol}
    d=np.load("../screen.npz");names=set(d["drug"])
    at=(labels[:,0]=="K562")&(labels[:,3].astype(float)==24);target=at&(labels[:,5].astype(float)==1000)&np.isin(labels[:,4],[n for n,k in mapname.items() if k in names])
    keep=target|(at&ctrl);cycle=Path("cycle.txt").read_text().splitlines()
    assert len(cycle)>=90 and len(cycle)<=105
    with h5py.File(RAW) as f:
        gene=read(f["var/gene_symbol"]);ens=read(f["var/ensembl_id"]);human=np.char.startswith(ens.astype(str),"ENSG")
        nom=Counter(gene[human]);ix={k:i for i,k in enumerate(gene) if human[i] and nom[k]==1}
        # Historical aliases are present in the original published cycle lists.
        aliases={"MLF1IP":"CENPU","FAM64A":"PIMREG","HN1":"JPT1","C19orf48":"C19orf48","UHRF1":"UHRF1","HIST1H4C":"H4C3","CDCA5":"CDCA5"}
        idx=[[ix[k] if k in ix else ix[aliases[k]] for k in part if k in ix or (k in aliases and aliases[k] in ix)] for part in (cycle[:43],cycle[43:])]
        x=f["X"];ptr=x["indptr"][:];nvar=len(gene)
        def blocks(valid):
            for lo in range(0,len(cells),4096):
                hi=min(lo+4096,len(cells));ii=np.flatnonzero(valid[cells[lo:hi]])
                if not len(ii):continue
                lower,upper=ptr[[lo,hi]];m=csr_matrix((x["data"][lower:upper],x["indices"][lower:upper],ptr[lo:hi+1]-lower),shape=(hi-lo,nvar))[ii]
                sizes=np.asarray(m.sum(1,dtype=float)).ravel();m=m.astype(float)
                m.data=np.log1p(1e4*m.data/np.repeat(sizes,np.diff(m.indptr)))
                yield cells[lo:hi][ii],m
        baseline=np.zeros(nvar)
        for ids,m in blocks(at&ctrl):baseline+=np.asarray(m.sum(0)).ravel()
        pool=np.where(human&(baseline>0)&np.array([nom.get(k,0)==1 for k in gene]))[0];pool=pool[np.argsort(baseline[pool],kind="stable")]
        bins=np.full(nvar,-1)
        for i,rr in enumerate(np.array_split(pool,24)):bins[rr]=i
        rng=np.random.default_rng(1024);weights=np.zeros((nvar,2));num=[]
        for c,genes in enumerate(idx):
            good=np.array([g for g in genes if bins[g]>=0]);controls=set()
            for g in good:
                same=pool[bins[pool]==bins[g]];same=np.setdiff1d(same,np.union1d(*idx))
                controls.update(rng.choice(same,min(len(same),43),replace=False))
            weights[good,c]+=1/len(good);weights[list(controls),c]-=1/len(controls);num.append([len(good),len(controls)])
        total=np.zeros((len(labels),4))
        for rr,m in blocks(keep):
            z=m@weights;phase=np.argmax(z,axis=1);active=np.max(z,axis=1)>0
            q=np.column_stack([z,active&(phase==0),active&(phase==1)])
            np.add.at(total,rr,q)
    n=w["n"];drug=np.unique(d["drug"]);raw=[];cross=[];measured=w["observed"]
    srcid=w["source_id"];mean=w["mean"][:,measured];source=w["source"][:,measured]
    physical=[]
    for k in drug:
        inds=np.flatnonzero(target & np.isin(labels[:,4],[nm for nm,key in mapname.items() if key==k]))
        er=[];cr=[];cw=[]
        for rep in ("rep1","rep2"):
            tested=inds[labels[inds,1]==rep]
            assert len(tested)>0
            cd=[];rr=[]
            for i in tested:
                ctrlids=(srcid==srcid[i])&ctrl;assert ctrlids.any()
                cd.append(total[i]/n[i]-np.sum(total[ctrlids],axis=0)/sum(n[ctrlids]))
                rr.append(mean[i]-source[srcid[i]])
            er.append(np.mean(rr,0));cr.append(np.mean(cd,0));cw.append(tested.tolist())
        raw.append(er);cross.append(cr);physical.append(cw)
    sym=w["symbols"][measured]
    panel_indices=[np.isin(sym,[aliases.get(g,g) for g in names])|np.isin(sym,names) for names in (cycle[:43],cycle[43:])]
    np.savez_compressed("reporters.npz",drug=drug,rna=raw,cycle=cross,symbol=sym,marker=panel_indices)
    out=dict(k562_wells=int(target.sum()),molecules=len(drug),replicates=2,formal_measured_genes=int(measured.sum()),
        full_transcriptome_score_S_G2M_marker_and_control=num,formal_S_G2M_marker=[int(m.sum()) for m in panel_indices],
        all_cycle_markers=len(cycle),signature_sha256=hashlib.sha256(Path("cycle.txt").read_bytes()).hexdigest())
    Path("measure.json").write_text(json.dumps(out,indent=2));print(out)

if __name__=="__main__":main()
