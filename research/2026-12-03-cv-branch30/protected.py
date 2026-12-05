"""Keep the assay's fitted common action effect while transferring state dependence."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from study_cv import save, sha


def protected_step(step, z, a, center, common):
    ref = np.broadcast_to(center,z.shape).copy()
    return common(a) + (step(z,a)-step(ref,a))


def main(root,hist):
    archive=np.load(root/"wm989/predictions.npz")
    external=json.loads((root/"wm989/scores.json").read_text())
    with (hist/"wm989_groups.tsv").open() as handle:
        groups=list(csv.DictReader(handle,delimiter="\t"))
    counts=sparse.load_npz(hist/"wm989_counts.npz").tocsr()
    counts=(sparse.diags(1e4/np.asarray(counts.sum(1)).ravel())@counts).tocsr()
    counts.data=np.log1p(counts.data)
    table={}
    for i,r in enumerate(groups):
        if int(r["n"])>=2:
            table.setdefault(r["library"],{})[r["clone"]]=i
    rows=[]
    full={}
    for j,path in enumerate(external["paths"]):
        tags=[s[:-6] for s in archive.files if s.startswith(f"p{j}_") and s.endswith("_truth")]
        metrics={k:[] for k in ("protected","swap","direct_clone_ridge")}
        idx=[table[name] for name in path["path"]]
        clones=sorted(set.intersection(*(set(x) for x in idx)),key=lambda c:hashlib.sha256(c.encode()).digest())
        for k in tags:
            y=archive[k+"_truth"]
            for lab,raw in (("protected","transfer"),("swap","swapped")):
                p=archive[k+"_common"]+archive[k+"_"+raw]-archive[k+"_no_state"]
                full[k+"_"+lab]=p
                metrics[lab].extend(np.sqrt(np.mean((p-y)**2,axis=1)).tolist())
            h=archive[k+"_clones"].tolist()
            tr=[c for c in clones if c not in h]
            genes=archive[k+"_genes"]
            def block(lib,ids):
                return counts[[idx[lib][c] for c in ids]][:,genes].toarray()
            x=block(0,tr)
            d=block(1,tr)-block(2,tr)
            scale=x.std(0)
            scale[scale<1e-8]=1
            z=(x-x.mean(0))/scale
            w=np.linalg.solve(z.T@z+.5*len(tr)*np.eye(64),z.T@(d-d.mean(0)))
            q=d.mean(0)+(block(0,h)-x.mean(0))/scale@w
            full[k+"_direct_clone_ridge"]=q
            metrics["direct_clone_ridge"].extend(np.sqrt(np.mean((q-y)**2,axis=1)).tolist())
        rows.append({k:float(np.mean(v)) for k,v in metrics.items()})
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    np.savez_compressed(root/"wm989/protected_predictions.npz",**full)
    save(root/"protected.json",dict(means=summary,paths=rows,source_sha=sha(root/"wm989/scores.json")))
if __name__=="__main__":
    main(*(Path(p) for p in sys.argv[1:]))
