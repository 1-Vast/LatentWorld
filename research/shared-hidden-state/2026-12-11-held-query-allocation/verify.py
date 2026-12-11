"""Recalculate saved prediction metrics without using either fitting objective."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from barcode_state import ACTIONS
from allocation import PAIRS
from cross_assay import encode


IGNORED = {"a","b","case","clones","known_to_old_archive","train_fold","train_prefix"}


def receipt(modes):
    total = defaultdict(list)
    contexts = defaultdict(list)
    for scope, view, group, pair, errors, size in modes:
        contexts[scope,view,group,pair].append((errors,size))
    pair_scores = {}
    for (scope,view,group,pair),sets in contexts.items():
        keys = list(sets[0][0])
        n = sum(r[1] for r in sets)
        result = {m:sum(q*vals[m] for vals,q in sets)/n for m in keys}
        pair_scores[f"{scope}/{view}/{group}/{pair}"]={m:np.sqrt(v) for m,v in result.items()}
        total[scope,view,group].append(result)
        total[scope,view,"all"].append(result)
    all_scores = {"/".join(k):{m:np.sqrt(np.mean([v[m] for v in r])) for m in r[0]}
                  for k,r in total.items()}
    return pair_scores,all_scores


def compare(got, archived):
    assert got.keys()==archived.keys()
    differences = []
    for k,d in got.items():
        assert d.keys()==archived[k].keys()
        differences.extend(abs(x-archived[k][n]) for n,x in d.items())
    assert max(differences)<1e-11
    return len(differences),float(max(differences))


def errors(f, valid, actual):
    y = f[actual][valid]
    if not np.isfinite(y).all():
        return None
    results = {}
    for k in f.files:
        if not k.startswith("actual_") and k not in IGNORED:
            d = f[k][valid]-y
            results[k]=float(np.mean((d-d.mean())**2))
    return results,len(y)


def verify(pair_root, shared_root, frozen):
    reg = json.loads((pair_root/"scores.json").read_text(encoding="utf-8"))
    other = json.loads((shared_root/"shared_scores.json").read_text(encoding="utf-8"))
    curves, paired_labels = [], {}
    for f in sorted((pair_root/"predictions").glob("*.npz")):
        name,p,k,a,b=f.stem.split("-")
        p,k,a,b=map(int,(p,k,a,b))
        group,pair=ACTIONS[p],f"{ACTIONS[a]}__{ACTIONS[b]}"
        with np.load(f,allow_pickle=False) as data:
            assert (data["train_fold"] != k).all()
            if name=="prefix_and_clone":
                assert (data["train_prefix"]!=p).all()
            valid=np.ones(len(data["clones"]),dtype=bool)
            for part in ("pooled","primary","remainder","pooled_pc5"):
                key="actual_"+part
                values=errors(data,valid,key)
                if values is not None:
                    curves.append((name,part,group,pair,*values))
                paired_labels[name,p,k,a,b,part]=np.sort(data[key])
    n1,e1 = (compare(got,reg[key]) for got,key in zip(receipt(curves),("by_pair","scores")))
    blocks,cycles=[],0
    max_cycle=0.
    for f in sorted((shared_root/"predictions").glob("*.npz")):
        name,p,k=f.stem.split("-")
        p,k=map(int,(p,k))
        group=ACTIONS[p]
        with np.load(f,allow_pickle=False) as data:
            a,b,c=data["a"],data["b"],data["case"]
            for l,r in PAIRS:
                use=(a==l)&(b==r)
                if not use.any():
                    continue
                for part in ("pooled","primary","remainder","pooled_pc5"):
                    key="actual_"+part
                    np.testing.assert_array_equal(np.sort(data[key][use]),paired_labels[name,p,k,l,r,part])
                    values=errors(data,use,key)
                    if values is not None:
                        blocks.append((name,part,group,f"{ACTIONS[l]}__{ACTIONS[r]}",*values))
            for i in np.unique(c):
                x={tuple(v):j for j,v in enumerate(zip(a,b)) if c[j]==i}
                if len(x)!=3:
                    continue
                for m in data.files:
                    if m in IGNORED or m.startswith("actual_"):
                        continue
                    error=data[m][x[0,1]]+data[m][x[1,2]]-data[m][x[0,2]]
                    max_cycle=max(max_cycle,float(abs(error)))
                cycles+=1
    n2,e2 = (compare(got,other[key]) for got,key in zip(receipt(blocks),("by_pair","scores")))
    assert cycles==other["cycle_checks"] and abs(max_cycle-other["max_cycle_error"])<1e-12
    # Measure where the pair-difference readout truly deletes a frozen RNA coordinate.
    spectrum = []
    for p,condition in enumerate(ACTIONS):
        for k in range(5):
            with np.load(frozen/condition/f"fold_{k}.npz",allow_pickle=False) as f:
                pset = [(a,b) for a,b in PAIRS if p!=2 or b!=2]
                initial = np.vstack((np.zeros((1,16)),np.eye(16)))
                u = encode(initial,np.repeat(condition.lower(),17),f)
                _, s, _ = np.linalg.svd(u[1:]-u[0],full_matrices=True)
                rank=int(np.count_nonzero(s>1e-9))
                assert rank==7
                for l,r in pset:
                    l,r = ACTIONS[l].lower(),ACTIONS[r].lower()
                    span = abs(f[f"branch_{l}_rho"]-f[f"branch_{r}_rho"])
                    spectrum.append({"prefix":condition,"fold":k,"pair":[l,r],
                                     "rank":int((span>1e-10).sum()),"min_delta":float(span.min())})
    return dict(pair_scores_reproduced=n1[0]+e1[0],joint_scores_reproduced=n2[0]+e2[0],
                score_maximum_error=max(n1[1],e1[1],n2[1],e2[1]),real_three_arm_cycles=cycles,
                largest_cycle_error=max_cycle,pair_difference_rank=spectrum)


if __name__=="__main__":
    print(json.dumps(verify(*(Path(v) for v in sys.argv[1:])),indent=2))
