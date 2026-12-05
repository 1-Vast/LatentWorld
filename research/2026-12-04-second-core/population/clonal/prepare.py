"""Link author cell, clonotype, physical well, donor, and purged start/mid/future visits."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

FOLDER=Path("/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/clonal")
ATLAS=Path("/root/autodl-tmp/datatset/cHSPCTrack/GSE334867_metacells.h5ad")


def readcol(obj):
    if isinstance(obj,h5py.Group):
        ix=obj["codes"][:]
        cats=obj["categories"]
        vals=cats.asstr()[:] if cats.dtype.kind in "OSU" else cats[:].astype(str)
        return np.where(ix<0,"",vals[np.maximum(0,ix)])
    return obj.asstr()[:] if obj.dtype.kind in "OSU" else obj[:]


def main():
    import sys
    full=FOLDER/"cells_with_clone_info.h5ad"
    paths=[full] if full.exists() else [FOLDER/"observation-metadata.h5",FOLDER/"additional-metadata.h5"]
    aliases={"clone":["clone_exp_id"],"well":["well_id"],"patient":["patient","donor_id","donor","vireo_donor","souporcell_donor"],
             "exp":["exp_id","experiment_id"],"day":["sample_day_as_int","sample_day"],"media":["condition"],
             "mc":["metacell_name","metacell"],"type":["cell_type","type"],"match":["matching_status"]}
    cols={};original={}
    if "--fields" in sys.argv:
        for name,options in aliases.items():
            for key in options:
                dest=FOLDER/(key+".h5")
                if dest.exists():
                    with h5py.File(dest) as f:cols[name]=readcol(f["value"] if "value" in f else f)
                    original[name]=key;break
    else:
        for path in paths:
            with h5py.File(path) as f:
                for name,options in aliases.items():
                    for key in options:
                        if key in f["obs"] and name not in cols:
                            cols[name]=readcol(f["obs"][key]);original[name]=key;break
    if "exp" not in cols:
        raise ValueError("Need separate experimental accession for physical well identity")
    required=set(aliases)-{"type","match"}
    assert required.issubset(cols), (required-set(cols),original)
    frame=pd.DataFrame(cols);frame["row"]=np.arange(len(frame))
    bad={"","none","nan","na","unassigned","doublet","unknown","unmatched","-1"}
    good=np.ones(len(frame),bool)
    genotyped_local=original["patient"] in ("vireo_donor","souporcell_donor")
    for k in (("clone","well","exp","media") if genotyped_local else ("clone","well","exp","media","patient")):
        good&=~frame[k].astype(str).str.lower().isin(bad).to_numpy()
    if "match" in frame:good&=frame["match"].eq("matched to well").to_numpy()
    fi=frame[good].copy()
    biological_patients=sorted(set(fi.patient.astype(str)))
    fi["wellkey"]=fi["exp"].astype(str)+"|"+fi["well"].astype(str)
    candidates=len(fi);nclone=fi["clone"].nunique()
    fields=["wellkey","media","exp"]+([] if genotyped_local else ["patient"])
    info=fi.groupby("clone")[fields].nunique()
    clone_ok=set(info.index[(info==1).all(1)])
    groups=fi.groupby("wellkey")[["clone"]+([] if genotyped_local else ["patient"])].nunique()
    well_ok=set(groups.index[(groups==1).all(1)])
    fi=fi[fi["clone"].isin(clone_ok)&fi.wellkey.isin(well_ok)].copy()
    # Vireo/souporcell IDs alone need an authored cross-experiment registry.
    # Holding the entire experiment keeps local genotyped donors on the same side.
    hold_unit="canonical_donor"
    if genotyped_local:
        hold_unit="experiment"; fi["patient"]=fi["exp"].astype(str)
    with h5py.File(ATLAS) as f:
        o=f["obs"];ids=o["_index"].asstr()[:]
        branches=sorted(k for k in o if k.endswith("_pseudotime"))
        matrix=np.stack([o[k][:] for k in branches],1)
        typ=readcol(o["type"])
    mi=pd.Index(ids).get_indexer(fi["mc"].astype(str))
    if (mi<0).all():
        # Author's metacell integer ID is the exact row in the metacell AnnData.
        mi=pd.to_numeric(fi["mc"],errors="coerce").fillna(-1).astype(int).to_numpy()
    fi=fi[(mi>=0)&(mi<len(ids))].copy(); mi=mi[(mi>=0)&(mi<len(ids))]
    if "type" in fi and original["mc"]=="metacell":
        ix=fi["type"].astype(str).isin(set(typ)).to_numpy()
        if ix.any():assert np.mean(fi["type"].astype(str).to_numpy()[ix]==typ[mi][ix])>.97
    p=matrix[mi]; finite=np.isfinite(p);cnt=finite.sum(1)
    fi=fi[cnt>0].copy(); p=p[cnt>0];finite=np.isfinite(p)
    flag=finite/finite.sum(1,keepdims=True)
    score=np.nansum(flag*p,axis=1)
    fi["value"]=score;fi["ix"]=np.arange(len(fi))
    fi["day"]=fi["day"].astype(str).str.extract(r"(\d+)").iloc[:,0].astype(float)
    keys=[];polys=[];covs=[];rows_by=[]
    for (clone,t),ff in fi.groupby(["clone","day"],sort=True):
        idx=ff["ix"].to_numpy(); v=score[idx];g=ff.iloc[0]
        salt=int.from_bytes(hashlib.sha256((str(clone)+str(t)).encode()).digest()[:8],"little")
        split=np.random.default_rng(salt).permutation(len(idx))
        left=v[split[::2]].mean();right=v[split[1::2]].mean() if len(split)>1 else np.nan
        keys.append((str(clone),str(g.patient),str(g.exp),str(g.wellkey),str(g.media),float(t),len(v),v.mean(),
                     v.var(ddof=1) if len(v)>1 else 0,left,right))
        polys.append(np.r_[flag[idx].mean(0),np.nan_to_num(flag[idx]*p[idx]).mean(0)])
        fields=np.column_stack([v,flag[idx]])
        covs.append(np.cov(fields,rowvar=False) if len(v)>1 else np.zeros((fields.shape[1],fields.shape[1])))
        rows_by.append(ff.row.to_numpy())
    names=["clone","patient","exp","well","media","time","n","value","s2","left","right"]
    per=pd.DataFrame(keys,columns=names)
    arrs={k:per[k].astype(str).to_numpy(dtype=str) if k in names[:5] else per[k].to_numpy() for k in names}
    np.savez_compressed("groups.npz",**arrs,summary=polys,cov=covs,types=branches,raw_rows=np.concatenate(rows_by),
                        offsets=np.cumsum([0]+list(map(len,rows_by))))
    pat={}
    for donor,gg in per.groupby("patient"):
        gs=gg.groupby("clone").size()
        pat[str(donor)]=dict(clones=int(len(gs)),triples=int((gs>=3).sum()),doublets=int((gs>=2).sum()),
            cultures=sorted(set(gg.exp)),media=sorted(set(gg.media)))
    result=dict(source_columns=original,hold_unit=hold_unit,demultiplexed_ids=biological_patients,raw_cells=len(frame),assigned_rows=candidates,assigned_clones=nclone,
                retained_cells=len(fi),retained_clones=per.clone.nunique(),physical_wells=per.well.nunique(),
                donors=pat,leg_lengths=per.groupby("clone").size().value_counts().to_dict(),
                dates=sorted(per.time.unique()),media=sorted(set(per.media)))
    Path("design.json").write_text(json.dumps(result,indent=2,default=int));print(result,flush=True)


if __name__=="__main__":main()
