"""Use the same fixed linear policy separately on earlier and later measurements."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from choice import PATHS, archive_panel, direct_tables, loss, path_panel, signed


def measure(d, screen, stable, winners, stages, output):
    ids, _, native, rna = path_panel(d, stages)
    held = np.array(list(combinations(range(len(ids)),2)))
    margin = screen[ids-1].mean(1)
    supported = stable[ids[held]-1].all(axis=1)
    supported &= winners[ids[held[:,0]]-1] != winners[ids[held[:,1]]-1]
    archived = {}
    result = dict(lineages=ids.tolist(), strict_pairs=int(supported.sum()), checkpoints={})
    for j, stage in enumerate(stages):
        candidate = {"native": [], "rna": []}
        for duo in held:
            tr = np.array([i for i in range(len(ids)) if i not in duo])
            pred = direct_tables(native[tr,j:j+1],rna[tr,j:j+1],margin[tr],
                                 native[duo,j:j+1],rna[duo,j:j+1])
            for space in candidate:
                candidate[space].append(pred[space,"linear",1.0])
        report = {}
        for space, entries in candidate.items():
            p = np.stack(entries)
            archived[f"{stage}_{space}"] = p
            target = margin[held]
            correct = (signed(p)*signed(target)==1).all(axis=1)
            report[space] = dict(regret=float(loss(p,target).mean()),
                                 strict_reversals=int(correct[supported].sum()),
                                 margin_rmse=float(np.sqrt(np.mean((p-target)**2))))
        result["checkpoints"][stage] = report
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output/("_".join(stages)+".npz"),**archived,held=held,lineages=ids)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d, y, stable, winners, _ = archive_panel(a.panel)
    print(json.dumps({"_".join(s):measure(d,y,stable,winners,s,a.out) for s in PATHS},indent=2))
