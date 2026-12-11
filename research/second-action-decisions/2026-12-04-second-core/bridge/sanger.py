"""Build donor-specific RNA from the public matrix and test the fixed bridge on whole batches."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from exercise_filter import curves, group_loss, loss, splits


def meta():
    columns=["Cell_state","Time_point","Cell_type","Donor","Cell_culture_batch","n_counts","total_counts"]
    return pd.read_csv(next(Path(".").glob("*cellMetadata.csv.gz")),usecols=columns)


def make_index():
    d=meta()
    stages=np.where(d.Cell_state=="uns","0",d.Time_point)
    assert set(stages)=={"0","16h","40h","5d"}
    group=pd.MultiIndex.from_arrays([d.Donor,d.Cell_type,stages],names=["Donor","Cell_type","stage"])
    codes,raw=pd.factorize(group,sort=True)
    np.savetxt("cell.index",codes,fmt="%d")
    bags=pd.DataFrame(list(raw),columns=["Donor","Cell_type","stage"])
    assert d.groupby("Donor").Cell_culture_batch.nunique().max()==1
    bags["batch"]=bags.Donor.map(d.drop_duplicates("Donor").set_index("Donor").Cell_culture_batch)
    bags["ncell"]=np.bincount(codes)
    bags.to_csv("groups.tsv",sep="\t",index=False)
    f=pd.read_csv(next(Path(".").glob("*geneMetadata.csv.gz")))
    p=pd.read_csv("/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv",sep="\t")
    ids=f.gene_ids.str.split(".").str[0]
    unique=set(ids[~ids.duplicated(keep=False)])
    panel=[g for g in p.gene_id if g in unique]
    lookup={g:i for i,g in enumerate(panel)}
    np.savetxt("gene.index",np.array([lookup.get(g,-1) for g in ids]),fmt="%d")
    Path("panel.txt").write_text("\n".join(panel)+"\n")
    print("Metadata",len(d),len(set(d.Donor)),len(panel),len(set(d.Cell_culture_batch)),flush=True)


def pack():
    d=meta(); bags=pd.read_csv("groups.tsv",sep="\t");genes=np.loadtxt("panel.txt",dtype=str)
    lib=np.fromfile("cell-libraries.f64")
    assert len(lib)==len(d)
    check={}
    for col in ("total_counts","n_counts"):
        v=d[col].to_numpy(float); dif=np.abs(v-lib)
        check[col]={"correlation":float(np.corrcoef(v,lib)[0,1]),"max":float(dif.max()),"mean_absolute":float(dif.mean())}
    assert max(x["correlation"] for x in check.values())>.99, check
    ci=np.loadtxt("cell.index",dtype=int)
    total=np.bincount(ci,weights=lib)
    counts=np.fromfile("bag-counts.f64").reshape(len(bags),len(genes))
    assert np.all(counts.sum(1)<=total+1e-7)
    e=np.log1p(1e6*counts/total[:,None])
    info={}
    for label in ("CD4_Memory","CD4_Naive"):
        sub=bags[(bags.Cell_type==label)&(bags.ncell>=10)]
        donors=[];batch=[];x=[]
        for donor,q in sub.groupby("Donor"):
            if set(("0","16h","40h")).issubset(q.stage):
                ix=[q.index[q.stage==h][0] for h in ("0","16h","40h")]
                donors.append(donor);batch.append(q.batch.iloc[0]);x.append(e[ix])
        info[label]=dict(donors=len(donors),batches=len(set(batch)))
        np.savez_compressed(label+".npz",x=x,donor=donors,batch=batch,genes=genes)
    Path("readback.json").write_text(json.dumps({"cells":len(d),"genes":len(genes),"library":check,"studies":info},indent=2))


def score(label):
    f=np.load(label+".npz"); y=f["x"]; d=f["donor"]; batches=f["batch"]
    scores={}; arrays={}; choices=[]; group=[]; donors=[]
    for i,(tr,te) in enumerate(splits(batches)):
        val={}
        for a,b in splits(batches[tr]):
            u,v=tr[a],tr[b]
            assert set(batches[u]).isdisjoint(batches[v]) and set(batches[v]).isdisjoint(batches[te])
            for (fam,key),p in curves(y[u],batches[u],y[v,0],batches[v]):
                if fam!="swap":
                    val.setdefault((fam,key),[]).extend([group_loss(loss(p,y[v,2]),batches[v])])
        best={k:min((h for fam,h in val if fam==k),key=lambda h:np.mean(val[k,h])) for k,h in val}
        best["swap"]=best["filter"]; choices.append(best)
        outs={fam:p for (fam,h),p in curves(y[tr],batches[tr],y[te,0],batches[te]) if h==best[fam]}
        for fam,p in outs.items():
            arrays[f"{i}/{fam}"]=p
            scores.setdefault(fam,[]).extend(loss(p,y[te,2]))
        disp=outs["filter"]-outs["baseline"]
        pairs=[]
        for j in range(len(te)):
            peers=(batches[te]==batches[te[j]])&(d[te]!=d[te[j]])
            assert peers.any()
            pairs.append(loss(outs["baseline"][j:j+1]+disp[peers],y[te[j],2:3]).mean())
        scores.setdefault("single swaps",[]).extend(pairs)
        arrays[f"{i}/truth"]=y[te,2]; arrays[f"{i}/donor"]=d[te];arrays[f"{i}/batch"]=batches[te]
        donors.extend(d[te]);group.extend(batches[te])
    bg=np.array(group);ug=np.unique(bg)
    per={k:np.array([np.asarray(v)[bg==b].mean() for b in ug]) for k,v in scores.items()}
    draws=np.random.default_rng(490).integers(len(ug),size=(15000,len(ug)))
    report=dict(dataset=label,donors=len(donors),batches=len(ug),genes=len(f["genes"]),
                mean={k:float(s.mean()) for k,s in per.items()},by_donor=scores,donor_id=donors,
                batch_id=group,by_batch={k:v.tolist() for k,v in per.items()},
                paired95={k:np.quantile((per["filter"]-v)[draws].mean(1),[.025,.975]).tolist() for k,v in per.items()},
                models=choices)
    np.savez_compressed(label+"-pred.npz",**arrays)
    Path(label+"-result.json").write_text(json.dumps(report,indent=2))
    print(label,report["mean"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="index":
        make_index()
    else:
        pack();score("CD4_Memory");score("CD4_Naive")
