"""Rebuild three-point cohorts without conditioning eligibility on a fourth draw."""
from collections import Counter
from pathlib import Path
import json
import numpy as np

ROOT=Path("/root/autodl-tmp")
OLD=ROOT/"lcw_temporal_lineage.TiIUlxdk"

if __name__=="__main__":
    d=np.load(ROOT/"lcw_corpora_20261204/large/temporal/edges.npz")
    ids=d["trajectory_id"];src=d["source_time_hours"];dt=d["elapsed_hours"]
    dataset=d["source_dataset_id"]; report={}
    x,y=d["source_x"],d["target_x"]
    xv,yv=d["source_valid"],d["target_valid"]
    for study,wanted in [("Cuomo",[0,24,48]),("Jerber",[264,720,1248])]:
        rows=np.flatnonzero(dataset==study)
        mask=d["source_observed"][rows].all(0)&d["target_observed"][rows].all(0)
        bag=[];count=[];uid=[];role=[];group=[];donor=[]
        for g in sorted(set(ids[rows])):
            ii=rows[ids[rows]==g];order=ii[np.argsort(src[ii])]
            read={int(src[k]):x[k,xv[k]][:,mask] for k in order}
            read.update({int(src[k]+dt[k]):y[k,yv[k]][:,mask] for k in order})
            if not set(wanted).issubset(read):continue
            uid.append(g);bag.append([read[t].mean(0) for t in wanted]);count.append([len(read[t]) for t in wanted])
            i=order[0];role.append(d["split"][i]);group.append(d["group_id"][i]);donor.append(d["source_canonical_donor_id"][i])
        bag=np.array(bag);uid=np.array(uid);role=np.array(role);group=np.array(group);donor=np.array(donor)
        z=np.load(OLD/(study+".npz"))
        new={s:i for i,s in enumerate(uid)}
        max_change=float(abs(z["bag"][:,:3]-bag[[new[i] for i in z["ids"]]]).max())
        assert max_change==0
        overlap={i+"/"+j:[len(set(g[role==i])&set(g[role==j])) for g in [uid,group,donor]]
                 for i in ("train","val","test") for j in ("train","val","test") if i<j}
        assert not any(sum(v) for v in overlap.values())
        report[study]={"old_roles":dict(Counter(z["role"])),"all_three_roles":dict(Counter(role)),
                      "overlap_trajectory_pool_donor":overlap,"common_expression_max_difference":max_change}
        np.savez_compressed(study+".npz",bag=bag,counts=count,ids=uid,groups=group,role=role,donors=donor,
                            time=wanted,genes=d["feature_names"][mask])
    Path("cohort.json").write_text(json.dumps(report,indent=2))
