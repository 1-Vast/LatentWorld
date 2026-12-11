"""Check repeat-culture agreement of the measured Blake H1 minus H5 RNA changes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


GROUPS = ("H1A","H5A","H1B","H5B")
DIRECTIONS = ("A_to_B","B_to_A")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def read(path, keys):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in keys}


def mse(x,y):
    return float(np.mean((x-y)**2))


def skill(error, baseline):
    return 1.-error/baseline if baseline>0 else None


def substitution(source,target):
    # Slots 0 and 1 are H1 and H5 in both cultures.
    a = source[0]-source[1]
    b = target[0]-target[1]
    xx, yy, xy = float(np.mean(a**2)),float(np.mean(b**2)),float(np.mean(a*b))
    ea, flipped = mse(a,b),mse(-a,b)
    np.testing.assert_allclose(flipped-ea,4*xy,atol=1e-12)
    output = dict(cosine=xy/np.sqrt(xx*yy) if xx*yy>0 else None,
                  source_rms=np.sqrt(xx),target_rms=np.sqrt(yy),
                  source_over_target_amplitude=np.sqrt(xx/yy) if yy>0 else None,
                  mse_same_contrast=ea,mse_zero_contrast=yy,mse_reversed_contrast=flipped,
                  skill_vs_zero=skill(ea,yy),reversed_skill_vs_zero=skill(flipped,yy))
    pooled = source.mean(axis=0)
    direct = {}
    for i,name in enumerate(("H1","H5")):
        own,swap = mse(source[i],target[i]),mse(source[1-i],target[i])
        common,null = mse(pooled,target[i]),mse(0.,target[i])
        direct[name] = dict(own_batch_substitution_mse=own,other_donor_substitution_mse=swap,
                            source_batch_mean_mse=common,zero_change_mse=null,
                            same_donor_skill_vs_other=skill(own,swap),
                            same_donor_skill_vs_batch_mean=skill(own,common))
    numeric = np.mean([d["other_donor_substitution_mse"]-d["own_batch_substitution_mse"] for d in direct.values()])
    np.testing.assert_allclose(numeric,xy,atol=1e-12)
    output["individual_change_substitutions"] = direct
    return output


def index_windows(d,c):
    node = {name:i for i,name in enumerate(d["node_id"])}
    ids = {}
    for g in GROUPS:
        r = np.flatnonzero(d["group_id"]==g)
        ids[g] = r[np.argsort(d["hours"][r])]
    windows = {}
    axes = c["axes"]
    if axes.ndim!=1 or len(np.unique(axes))!=len(axes) or np.any((axes<0)|(axes>=d["rna"].shape[1])):
        raise ValueError("Invalid prior scoring gene order")
    observed = np.broadcast_to(d["observed"],d["rna"].shape)
    for j,(g,src,end,horizon) in enumerate(zip(c["group"],c["source_id"],c["end_id"],c["horizon"])):
        if g not in GROUPS:
            continue
        origin,final = node[src],node[end]
        series = ids[g]
        i = np.flatnonzero(series==origin).item()
        k = np.flatnonzero(series==final).item()
        if k-i != int(horizon)+1:
            raise ValueError("Measured nodes do not match the registered number of edges")
        cut = series[k-int(horizon)]
        t = tuple(map(float,d["hours"][[origin,cut,final]]))
        assert t[0] == c["start_hours"][j] and t[0] < t[1] < t[2]
        assert observed[np.ix_([origin,cut,final],axes)].all()
        assert d["donor_id"][origin] == c["donor"][j] == d["donor_id"][final]
        values = d["rna"][np.ix_([origin,cut,final],axes)].astype(float)
        np.testing.assert_allclose(values[-1]-values[0],c["truth"][j],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(values[0],c["source"][j],rtol=1e-6,atol=1e-6)
        row = windows.setdefault(t,{})
        if g in row:
            raise ValueError("Duplicate registered query in a batch")
        row[g] = (values,d["node_id"][[origin,cut,final]].tolist())
    return axes,windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("nodes","change","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    d=read(args.nodes,("rna","observed","group_id","donor_id","hours","node_id","feature_names","study"))
    assert str(d["study"].item())=="Blake_GSE98411" and len(set(d["node_id"]))==len(d["node_id"])
    donors={}
    for g in GROUPS:
        donors[g]=str(np.unique(d["donor_id"][d["group_id"]==g]).item())
    assert donors["H1A"]==donors["H1B"] and donors["H5A"]==donors["H5B"] and donors["H1A"]!=donors["H5A"]
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(nodes_sha256=sha(args.nodes),donors=donors,source_exclusion="author outlier H1B_D0",panels={})
    assert "H1B_D0" not in set(d["node_id"])
    all_axes=[];cohorts=[]
    for direction in DIRECTIONS:
        path=args.change/"Blake_GSE98411"/direction/"changes.npz"
        c=read(path,("axes","group","source_id","end_id","horizon","start_hours","donor","source","truth"))
        axes,windows=index_windows(d,c)
        all_axes.append(axes)
        complete=[];coverage=[];vectors={"gene_indices":axes,"gene_ids":d["feature_names"][axes]}
        for t,blocks in sorted(windows.items()):
            missing=[g for g in GROUPS if g not in blocks]
            absent=[f"{g}@{time:g}h" for g in missing for time in t
                    if not np.any((d["group_id"]==g)&(d["hours"]==time))]
            coverage.append(dict(hours=t,groups_present=sorted(blocks),missing_groups=missing,missing_nodes=absent))
            if missing:
                continue
            values=np.stack([blocks[g][0] for g in GROUPS])
            desc=dict(hours=t,node_ids={g:blocks[g][1] for g in GROUPS},comparisons={})
            for name,i,j in (("source_to_future",0,2),("cut_to_future",1,2),("source_to_cut",0,1)):
                delta=values[:,j]-values[:,i]
                dt=t[j]-t[i]
                key=f"w{len(complete)}_"+name
                vectors[key+"_changes"]=delta
                vectors[key+"_hourly_rates"]=delta/dt
                a,b=delta[:2],delta[2:]
                desc["comparisons"][name]=dict(elapsed_hours=dt,batch_A_to_B=substitution(a,b),
                    batch_B_to_A=substitution(b,a),average_rate_contrast_mse=mse((a[0]-a[1])/dt,(b[0]-b[1])/dt))
            complete.append(desc)
        report["panels"][direction]=dict(prior_sha256=sha(path),scored_genes=len(axes),coverage=coverage,
                                         complete_schedule_count=len(complete),complete=complete)
        cohorts.append([(v["hours"],v["groups_present"]) for v in coverage])
        np.savez_compressed(args.out/(direction+"_vectors.npz"),**vectors)
    assert cohorts[0]==cohorts[1] and not np.intersect1d(*all_axes).size
    report["verified"]=True
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({d:c["complete_schedule_count"] for d,c in report["panels"].items()}))


if __name__=="__main__":
    main()
