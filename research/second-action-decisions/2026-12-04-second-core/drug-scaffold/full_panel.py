"""Replace the 64 response genes on exactly the same assays with the observed formal human vocabulary."""
import json
from pathlib import Path
import numpy as np
from panel import BASE

def main():
    r=np.load("sci-wells-2048.npz");s=dict(np.load("screen.npz"));a=np.load(BASE/"panel.npz")
    by={tuple(u):i for i,u in enumerate(r["labels"])}
    wells=np.array([by[tuple(row)] for row in a["labels"]]);obs=r["observed"]
    keep=np.array([np.where(r["genes"]==g)[0][0] for g in a["genes"]]);source_index=r["source_id"][wells]
    assert np.all(source_index>=0)
    z=r["mean"][wells];ctl=r["source"][source_index]
    assert np.array_equal(z[:,keep],a["target"]) and np.array_equal(ctl[:,keep],a["source"])
    delta=z[:,obs]-ctl[:,obs];la=a["labels"];parts=[];baseline={}
    for c in np.unique(s["cell"]):
        ix=(la[:,0]==c)&(la[:,3].astype(float)==24);baseline[c]=np.unique(ctl[ix][:,obs],axis=0).mean(0)
    for c,k in zip(s["cell"],s["drug"]):
        ix=(la[:,0]==c)&(la[:,3].astype(float)==24)&(la[:,5].astype(float)==1000)&(a["drug"]==k)
        rep=la[ix,1];parts.append(np.mean([delta[ix][rep==p].mean(0) for p in np.unique(rep)],0))
    target=Path("formal");target.mkdir(exist_ok=True)
    s["delta"]=np.stack(parts);s["rna0"]=np.stack([baseline[c] for c in s["cell"]])
    np.savez_compressed(target/"screen.npz",**s)
    receipt=dict(genes=int(obs.sum()),forms=len(wells),cell_drug=len(parts),reconciled_genes=len(keep),
                 max_rna_difference=float(np.max(abs(z[:,keep]-a["target"]))),max_DMSO_difference=float(np.max(abs(ctl[:,keep]-a["source"]))))
    (target/"receipt.json").write_text(json.dumps(receipt,indent=2))

if __name__=="__main__":main()
