"""Rebuild both complete dose grids from the deposited condition/subtype per cell."""
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np


def doses(sample, prefix):
    if sample.startswith("CONTROL_CD3_"):
        return 0.,0.
    if sample.startswith("CONTROL_"):
        return None
    patterns={"Dasa":"Dasatinib_([0-9p]+)_Halcinonide_([0-9p]+)_CD3",
              "Moto":"Motolimod_([0-9p]+)_Tacrolimus_([0-9p]+)_CD3"}
    found=re.fullmatch(patterns[prefix]+r"(_[0-9]+)?", sample)
    if found is None:
        raise ValueError(sample)
    return tuple(float(x.replace("p",".")) for x in found.groups()[:2])


def main():
    data=json.loads(Path("obs.json").read_text())
    arrays={}
    audit={}
    for group,batch in [("Dasa","COMB-DOS1"),("Moto","COMB-DOS2")]:
        ids=np.flatnonzero(np.array(data["batch"])==batch)
        names=np.array(data["sample_id"])[ids]
        converted={s:doses(s,group) for s in set(names)}
        rows=[converted[name] for name in names]
        levels=[sorted({q[j] for q in rows if q}) for j in range(2)]
        label_names=["cell_type_fullname_mapped","cell_type_coarse"]
        audit[group]={"levels_nM":levels,"all_cells":len(ids),"all_samples":len(set(names)),
                      "excluded_resting":sum(q is None for q in rows),
                      "origin_activation_control_names":sorted(s for s,q in converted.items() if q==(0,0))}
        for suffix,column in zip(["fine","coarse"],label_names):
            phenotype=np.asarray(data[column])[ids]
            labels=sorted(set(phenotype))
            counts=np.zeros((len(levels[0]),len(levels[1]),len(labels)),int)
            for q,label in zip(rows,phenotype):
                if q is not None:
                    counts[levels[0].index(q[0]),levels[1].index(q[1]),labels.index(label)]+=1
            key=f"{group}_{suffix}"
            arrays[key]=counts
            audit[group][suffix]=labels
        audit[group]["per_grid_count"]=counts.sum(-1).tolist()
        audit[group]["cells_scored_or_available_for_training"]=int(counts.sum())
        audit[group]["independent_sample_strings_per_grid"]={
            str(q):sum(c==q for c in converted.values()) for q in set(converted.values()) if q}
    Path("metadata.json").write_text(json.dumps(audit,indent=2))
    np.savez_compressed("counts.npz",**arrays)


if __name__=="__main__":
    main()
