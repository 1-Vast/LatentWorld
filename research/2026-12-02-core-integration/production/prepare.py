"""Build compact actual-cell archives for the public training and rollout commands."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
PAST=RESEARCH/"2026-12-02-staged-world"
INPUTS=HERE/"inputs"


def cols(panel,genes):
    return [np.flatnonzero(panel==g).item() for g in genes]


def tabula(genes):
    raw_file=RESEARCH.parent/"datatset/CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad"
    with h5py.File(raw_file) as f:
        ob=f["obs"]
        def category(name):
            c=ob[name]
            return c["categories"].asstr()[:][c["codes"][:]]
        keep=(category("tissue")=="blood")&np.char.startswith(np.asarray(category("assay"),str),"10x")&ob["is_primary_data"][:]
        donors=category("donor_id")
        r=f["raw/X"]
        ptr=r["indptr"][:]
        names=f["raw/var/_index"].asstr()[:]
        lookup=np.full(len(names),-1,int);lookup[cols(names,genes)]=np.arange(len(genes))
        results={}
        for donor in ("TSP1","TSP10"):
            ids=np.sort(np.random.default_rng(23).choice(np.flatnonzero(keep&(donors==donor)),128,replace=False))
            values=[]
            for i in ids:
                s=slice(ptr[i],ptr[i+1]);v=r["data"][s];which=lookup[r["indices"][s]]
                counts=np.bincount(which[which>=0],weights=v[which>=0],minlength=len(genes))
                values.append(np.log1p(counts*1e4/v.sum()))
            results[donor]=np.asarray(values,"f4"),ids
    return results


def main():
    INPUTS.mkdir(exist_ok=True)
    genes=np.load(PAST/"drug/panel.npz",allow_pickle=False)["genes"]
    common=dict(feature_names=genes,expression_unit=np.array("log1p_normalized"),observation_unit=np.array("cell"),
                species=np.array("human"),normalization_target_sum=np.array(10000.))
    pb=np.load(PAST/"pretrain/data/pbmc_transfer.npz",allow_pickle=False)
    ids=np.random.default_rng(23).choice(len(pb["x"]),2048,replace=False)
    data=tabula(genes)
    sets=[("PBMC3k","train",pb["x"][ids][:,cols(pb["gene"],genes)])]
    sets.extend((donor,split,data[donor][0]) for donor,split in (("TSP1","val"),("TSP10","test")))
    xx,gr,role=[],[],[]
    for group,split,values in sets:
        bags=values.reshape(-1,16,len(genes))
        xx.extend(bags);gr.extend([group]*len(bags));role.extend([split]*len(bags))
    x=np.stack(xx)
    np.savez_compressed(INPUTS/"static.npz",**common,source_x=x,source_valid=np.ones(x.shape[:2],bool),
                        source_observed=np.ones((len(x),len(genes)),bool),source_id=np.array(gr),
                        group_id=np.array(gr),split=np.array(role))
    history=np.load(RESEARCH/"2026-12-01-partial-observation/intervals/jerber_means.npz",allow_pickle=False)
    sample=np.load(PAST/"tau/Jerber-cell-panel.npz",allow_pickle=False)
    ix=cols(history["gene"],genes)
    draws=sample["draws"][...,ix]
    assert np.array_equal(sample["counts"],history["counts"])
    ok=(sample["counts"]>=10).all(1)
    donor,pool,unit=[history[k] for k in ("donor","pool","unit")]
    held=set(donor[ok&(unit=="pool1")]);eligible=ok&(unit=="pool10")&~np.isin(donor,list(held))
    train_names=sorted(set(donor[eligible]),key=lambda s:hashlib.sha256(s.encode()).digest())
    val=set(train_names[::5])
    rows=[]
    for i in np.flatnonzero(eligible|(ok&(unit=="pool1"))):
        path=f"Jerber/{donor[i]}/{pool[i]}"
        split="test" if unit[i]=="pool1" else ("val" if donor[i] in val else "train")
        for h,dt in enumerate((456.,528.)):
            rows.append((i,h,path,split,dt))
    people=np.array([donor[i] for i,h,p,s,dt in rows]);splits=np.array([s for i,h,p,s,dt in rows])
    src=np.stack([draws[i,h] for i,h,p,s,dt in rows]);tar=np.stack([draws[i,h+1] for i,h,p,s,dt in rows])
    assert np.isfinite(src).all() and np.isfinite(tar).all()
    n=len(rows)
    archive=dict(**common,source_x=src,target_x=tar,source_valid=np.ones(src.shape[:2],bool),target_valid=np.ones(tar.shape[:2],bool),
                 source_observed=np.ones((n,len(genes)),bool),target_observed=np.ones((n,len(genes)),bool),group_id=people,
                 source_id=np.array([f"{p}/D{history['days'][h]}" for i,h,p,s,dt in rows]),
                 target_id=np.array([f"{p}/D{history['days'][h+1]}" for i,h,p,s,dt in rows]),
                 split=splits,trajectory_id=np.array([p for i,h,p,s,dt in rows]),step_index=np.array([h for i,h,p,s,dt in rows]),
                 source_kind=np.array("pretreatment"),endpoint_label=np.array("natural differentiation"),protocol=np.array("group"),
                 condition_id=np.full(n,"natural"),family_id=np.full(n,"natural"),background_id=np.full(n,"Jerber"),
                 event=np.zeros(n,"i8"),elapsed_hours=np.array([dt for i,h,p,s,dt in rows],dtype="f4"),
                 action_version=np.array("natural-v1"),dose_unit=np.array("abstract"),active=np.zeros(n,bool),intensity=np.zeros(n,"f4"))
    np.savez_compressed(INPUTS/"edges.npz",**archive)
    test=np.flatnonzero(splits=="test")
    start=test-archive["step_index"][test]
    exclude={"split","target_id","target_x","target_observed","target_valid","group_id","protocol"}
    query={}
    for k,v in archive.items():
        if k in exclude:
            continue
        if k in ("source_id","source_x","source_observed","source_valid"):
            query[k]=v[start]
        elif v.ndim and len(v)==n and k!="feature_names":
            query[k]=v[test]
        else:
            query[k]=v
    query["query_id"]=np.array([f"{r}/step{t}" for r,t in zip(query["trajectory_id"],query["step_index"])])
    np.savez_compressed(INPUTS/"query.npz",**query)
    all_means=np.stack([history["mean"][i,h+1,ix] for i,h,p,s,dt in rows if s=="test"])
    np.savez_compressed(INPUTS/"references.npz",all_cell_means=all_means,pbmc_cell_rows=ids,
                        tabula_val_rows=data["TSP1"][1],tabula_test_rows=data["TSP10"][1],
                        test_cell_counts=np.array([sample["counts"][i,h+1] for i,h,p,s,dt in rows if s=="test"]))
    receipt=dict(genes=len(genes),static_cells={k:len(v) for k,s,v in sets},
                 jerber={s:dict(donors=len(set(people[splits==s])),histories=int((splits==s).sum()//2)) for s in ("train","val","test")},
                 fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS.glob("*.npz")})
    (HERE/"sources.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(receipt)


if __name__=="__main__":
    main()
