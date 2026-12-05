"""Prepare independent-unit panels from published early observations and later readouts."""
import csv, gzip, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.io import mmread

ROOT=Path("../lcw_three_tests_20261202a")
OUT=Path("panels")
OUT.mkdir(exist_ok=True)

def save(name, **values):
    np.savez_compressed(OUT/(name+".npz"), **values)

def larry():
    src=ROOT/"larry-source"
    with gzip.open(src/"metadata.txt.gz","rt") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    mat=mmread(src/"clone_matrix.mtx.gz").tocsc()
    good=np.diff(mat.indptr)==1
    ids=np.full(len(rows),-1); ids[good]=mat.indices[mat.indptr[:-1][good]]
    taxonomy=sorted({r["Cell type annotation"] for r in rows})
    z=np.load(ROOT/"larry.npz")
    for k,arm in enumerate(z["arms"]):
        y=np.zeros((mat.shape[0],len(taxonomy)),int)
        for i,r in enumerate(rows):
            if good[i] and r["Time point"] in ("6","6.0") and r["Cytokine condition"]==arm:
                y[ids[i],taxonomy.index(r["Cell type annotation"])]+=1
        y=y[z["clone"]]
        np.testing.assert_array_equal(y.sum(1),z["count"][:,3+k])
        keep=(z["count"][:,0]>0)&(y.sum(1)>0)
        save(str(arm),x=z["x"][keep,0],y=y[keep]/y[keep].sum(1)[:,None],
             group=z["clone"][keep].astype(str),split=z["split"][keep],classes=taxonomy,
             source_n=z["count"][keep,0],future_n=y[keep].sum(1))

def assay_matrix(name):
    with h5py.File("raw/"+name+".h5") as f:
        root=f["matrix"]
        bc=root["barcodes"].asstr()[:]; names=root["features/name"].asstr()[:]
        values=sparse.csr_matrix((root["data"][:].astype(float),root["indices"][:],root["indptr"][:]),
                                  shape=tuple(root["shape"][:][::-1]))
    if name=="atac":
        keys=[]
        for i,peak in enumerate(names):
            hit=re.fullmatch(r"(chr(?:[0-9]+|X|Y)):(\d+)-(\d+)",peak)
            if hit:keys.append((i,(hit[1],int(hit[2])//5000000)))
        labels=sorted({k for _,k in keys}); pos={k:i for i,k in enumerate(labels)}
        proj=sparse.csr_matrix((np.ones(len(keys)),([i for i,_ in keys],[pos[k] for _,k in keys])),shape=(len(names),len(labels)))
        values=values@proj
    totals=np.asarray(values.sum(1)).ravel()
    values=(sparse.diags(10000/np.maximum(totals,1))@values).tocsr()
    values.data=np.log1p(values.data)
    return bc,values

def celltag():
    with open("raw/clone_map.csv") as f: rows=list(csv.DictReader(f))
    membership=defaultdict(set)
    for r in rows:membership[r["cell.bc"]].add(r["clone.id"])
    kept={r["cell.bc"]:r for r in rows if len(membership[r["cell.bc"]])==1}
    cells=list(kept.values())
    early={m:{r["cell.bc"].split("-"+m+"-")[1]:r["clone.id"] for r in cells if r["day"]=="d2" and r["assay"]==m} for m in ("rna","atac")}
    future=[r for r in cells if r["day"]=="d5" and r["assay"]=="rna"]
    labels=sorted({r["cell_type2"] for r in future})
    groups=sorted(set(early["rna"].values())&{r["clone.id"] for r in future},
                  key=lambda i:hashlib.sha256(("origin50-celltag"+i).encode()).digest())
    groups=np.array(groups); ix={g:i for i,g in enumerate(groups)}
    split=np.array(["test" if i%5>=3 else "train" for i in range(len(groups))])
    rep=np.zeros((len(groups),2,len(labels)),int)
    for r in future:
        if r["clone.id"] in ix:
            batch=r["cell.bc"].split("-")[0];assert batch in ("d5r1","d5r2"),batch
            rep[ix[r["clone.id"]],int(batch[-1])-1,labels.index(r["cell_type2"])]+=1
    parts={}; stats={"ambiguous_barcodes":sum(len(v)>1 for v in membership.values()),"taxonomy":labels}
    for m in ("rna","atac"):
        bcs,x=assay_matrix(m)
        ids=defaultdict(list)
        for i,bc in enumerate(bcs):
            g=early[m].get(bc)
            if g in ix:ids[ix[g]].append(i)
        stats[m+"_early_map_matched"]=sum(bc in early[m] for bc in bcs)
        stats[m+"_early_rows"]=len(early[m])
        assert stats[m+"_early_map_matched"]==len(early[m])
        agg=np.zeros((len(groups),x.shape[1]),np.float32)
        counts=np.zeros(len(groups),int)
        for i,idx in ids.items():
            agg[i]=np.asarray(x[idx].mean(0)).ravel();counts[i]=len(idx)
        fit=(split=="train")&(counts>0)
        idx=np.argsort(-agg[fit].mean(0),kind="stable")[:1024]
        sel=idx[np.argsort(-agg[fit][:,idx].var(0),kind="stable")[:128]]
        parts[m]=agg[:,sel]; parts[m+"_n"]=counts;parts[m+"_index"]=sel
        halves=np.full((len(groups),2,len(sel)),np.nan)
        for i,idx in ids.items():
            if len(idx)>1:
                order=sorted(idx,key=lambda j:hashlib.sha256(bcs[j].encode()).digest())
                for h in range(2):halves[i,h]=np.asarray(x[order[h::2]][:,sel].mean(0)).ravel()
        parts[m+"_half"]=halves
    y=rep.sum(1); assert (y.sum(1)>0).all() and (parts["rna_n"]>0).all()
    save("CellTag",x=parts.pop("rna"),y=y/y.sum(1)[:,None],group=groups,split=split,
         rep=rep,classes=labels,**parts)
    stats.update(eligible=len(groups),split={s:int(sum(split==s)) for s in set(split)})
    Path("celltag_join.json").write_text(json.dumps(stats,indent=2))

def other():
    root=next(Path("..").glob("lcw_origin30_20261203.*"))
    rows=json.loads((root/"panel.json").read_text())
    for plate in sorted({r["plate"] for r in rows if r["split"] in ("fresh_dose","fresh_branch")}):
        te=[r for r in rows if r["plate"]==plate and r["h"]==24 and r["dose"]==r["ref_dose"]]
        if not te:continue
        tr=[r for r in rows if r["split"]=="development" and r["line"]==te[0]["line"] and r["h"]==24
            and r["dose"]==r["ref_dose"] and r["batch"]!=te[0]["batch"]]
        rs=tr+te
        assert tr and not {r["batch"] for r in tr}&{r["batch"] for r in te}
        save("imaging_"+plate,x=np.array([r["x"][:6] for r in rs]),y=np.array([[r["m"]] for r in rs]),
             group=[r["plate"]+"-"+r["well"] for r in rs],split=["train"]*len(tr)+["test"]*len(te),batch=[r["batch"] for r in rs])
    data=np.load(ROOT/"multiome.npz")
    for hold in range(4):
        tr=np.arange(4)!=hold
        raw=data["x"][:,0].mean(1)
        top=np.argsort(-raw[tr].mean(0),kind="stable")[:1024]
        sel=top[np.argsort(-raw[tr][:,top].var(0),kind="stable")[:128]]
        source=raw[:,sel]
        end=data["x"][:,2].mean(1)[:,sel]
        save("CD34_"+str(hold),x=source,y=end-source,atac=data["a"][:,0].mean(1),
             group=data["donor"],split=np.where(tr,"train","test"),gene_index=sel)
if __name__=="__main__":
    larry();celltag();other()
    print([(f.stem,np.load(f)["x"].shape) for f in sorted(OUT.glob("*.npz"))])

