"""Rebuild name/parent structure joins from the archived sci-Plex and independent PRISM tables."""
from pathlib import Path
import hashlib
import json
from collections import Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize

BASE=Path("/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug")
DRUG=Path("/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/data.npz")

def parent(s):
    m=Chem.MolFromSmiles(str(s))
    return rdMolStandardize.ChargeParent(m) if m is not None else None

def chem(m):
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    return Chem.MolToInchiKey(m),MurckoScaffold.MurckoScaffoldSmiles(mol=m) or "ACYCLIC",fp.GetFingerprintAsNumPy(m)

def assignment(scaffolds,slots):
    count=Counter(scaffolds);load=np.zeros(slots);fold={}
    for group,n in sorted(count.items(),key=lambda z:(-z[1],hashlib.sha256(z[0].encode()).digest())):
        k=int(np.argmin(load));load[k]+=n;fold[group]=k
    return np.array([fold[k] for k in scaffolds])

def main():
    d=np.load(BASE/"panel.npz");a=np.load(DRUG);rows=json.loads((BASE/"chemistry.json").read_text())
    c={k["key"]:chem(parent(k["smiles"])) for k in rows}
    assert all(k==v[0] for k,v in c.items())
    info={};l=d["labels"];ctl={};repcount={}
    for cell in np.unique(l[:,0]):
        ix=(l[:,0]==cell)&(l[:,3].astype(float)==24)
        ctl[cell]=np.unique(d["source"][ix],axis=0).mean(0)
    for cell,key,val in d["functional"]:
        ix=(d["drug"]==key)&(l[:,0]==cell)&(l[:,3].astype(float)==24)&(l[:,5].astype(float)==1000)
        if ix.any():
            diff=d["target"][ix]-d["source"][ix]; reps=np.unique(l[ix,1])
            info[cell,key]=(float(val),np.mean([diff[l[ix,1]==r].mean(0) for r in reps],0));repcount[cell,key]=len(reps)
    cells,keys=map(np.array,zip(*sorted(info)));unique,ids=np.unique(keys,return_inverse=True)
    y,rna=zip(*(info[c,k] for c,k in zip(cells,keys)))
    sc=np.array([c[k][1] for k in unique]);fp=np.stack([c[k][2] for k in keys]);mo=[]
    for k in keys:
        m=np.unique(a["mo"][a["drug"]==k],axis=0);assert len(m)==1;mo.append(m[0])
    np.savez_compressed("screen.npz",drug=keys,cell=cells,y=y,delta=np.stack(rna),rna0=np.stack([ctl[c] for c in cells]),
       fp=fp,mo=mo,scaffold=sc[ids],fold=assignment(sc,5)[ids],reps=[repcount[c,k] for c,k in zip(cells,keys)])
    report=dict(assay="PRISM 19Q4 HTS, 2.5 µM log2FC",probe="sci-Plex 24 h 1 µM vehicle-subtracted RNA",
        genes=d["genes"].tolist(),n=len(y),drugs=len(unique),scaffolds=len(set(sc)),acyclic=int((sc=="ACYCLIC").sum()),
        by_cell=dict(Counter(cells)),replicates=dict(Counter(repcount.values())),direct_observations=dict(
            input_only="DMSO RNA mean across unique exact contemporaneous matched-control means per cell line, same for all test drugs",
            test_scaffold="no training functional or post-treatment RNA for any drug with this Murcko scaffold"),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE/"panel.npz",BASE/"chemistry.json",DRUG)})
    Path("panel.json").write_text(json.dumps(report,indent=2));print(report["n"],report["drugs"],report["scaffolds"],report["by_cell"])

if __name__=="__main__":main()
