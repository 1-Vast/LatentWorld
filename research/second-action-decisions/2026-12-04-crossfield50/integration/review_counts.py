"""Independently enumerate replicate-selected pairs and score frozen model contrasts."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np


def single_top(v):
    ordered = np.argsort(v)
    if v[ordered[-1]]-v[ordered[-2]] <= 1e-10:
        return None
    return int(ordered[-1])


def check(panel, modeldir):
    archive = Path("/root/autodl-tmp/lcw_branch_native_functional_20261204a")
    d = np.load(archive/(panel+"-input.npz"))
    ids, phase, rep = d["ids"], d["stage"], d["rep"]
    pairs = {}
    for path in (modeldir/"primary"/panel).glob("fold-*.npz"):
        fit = np.load(path); lookup = dict(zip(fit["query"],fit["graph"]))
        for i,j in combinations(sorted(lookup),2):
            if phase[i]==phase[j]:
                assert ids[i]!=ids[j] and (i,j) not in pairs
                assert ids[i] not in ids[fit["train"]] and ids[j] not in ids[fit["train"]]
                pairs[i,j] = (lookup[i],lookup[j])
    n = repeated = possible = new_full = opposite_full = third_ties = 0
    included, groups, all_pairs, visits = set(), set(), set(), Counter()
    correct=Counter(); subset=Counter(); complete=Counter()
    # Each row pair is assembled from source metadata, independently of fold order.
    for i,j in combinations(range(len(ids)),2):
        if ids[i]==ids[j] or phase[i]!=phase[j]:
            continue
        peers=(phase==phase[i]) & (ids!=ids[i]) & (ids!=ids[j])
        if not peers.any():
            continue
        possible += 1
        a,b=pairs[i,j]
        for held in range(rep.shape[-1]):
            seen=sorted(set(range(rep.shape[-1]))-{held})
            values=[[single_top(rep[k,:,r]) for r in seen] for k in (i,j)]
            if any(None in v or v[0]!=v[1] for v in values):
                continue
            p,q=values[0][0],values[1][0]
            if p==q:
                continue
            n+=1; included.add((i,j,p,q)); all_pairs.add((i,j))
            groups.update((str(ids[i]),str(ids[j])))
            visits[str(phase[i])]+=1
            u=rep[i][:,seen].mean(axis=1);v=rep[j][:,seen].mean(axis=1)
            left,right=rep[i,:,held],rep[j,:,held]
            actual=np.sign([left[p]-left[q],right[p]-right[q]])
            confirmed=np.array_equal(actual,[1,-1]);repeated+=int(confirmed)
            third_ties+=int(np.any(actual==0))
            observed_full_top=single_top(left)==p and single_top(right)==q
            opposite_full+=int(observed_full_top)
            new_full+=int(single_top(left)!=single_top(right)
                          and single_top(left) is not None and single_top(right) is not None)
            modes={"unchanged":(a,b),"fix_pair_mean":((u+v+a-b)/2,(u+v-a+b)/2),
                   "fix_pair_difference":((a+b+u-v)/2,(a+b-u+v)/2),"full_measured":(u,v)}
            for name,(aa,bb) in modes.items():
                pred=np.sign([aa[p]-aa[q],bb[p]-bb[q]])
                hit=np.array_equal(pred,actual) and np.all(actual!=0)
                correct[name]+=int(hit)
                subset[name]+=int(hit and confirmed)
                complete[name]+=int(single_top(aa)==single_top(left) and single_top(bb)==single_top(right)
                                    and None not in [single_top(aa),single_top(bb)])
    assert possible==len(pairs)
    return dict(input_lineages=len(set(ids)),input_menus=len(ids),matched_source_stage_pairs=possible,
                selected_records=n,distinct_pair_and_drugs=len(included),
                distinct_source_stage_pairs=len(all_pairs),participating_lineages=sorted(groups),
                phase_occurrences=dict(visits),repeat_pair_order=repeated,held_pair_ties=third_ties,
                repeat_both_full_top=opposite_full,held_full_different_tops=new_full,
                correct_pair_order=dict(correct),correct_on_order_replicated_subset=dict(subset),
                both_actual_full_tops=dict(complete))


if __name__=="__main__":
    root,out=map(Path,sys.argv[1:])
    out.write_text(json.dumps({n:check(n,root) for n in ("CHLA9","A673")},indent=2))
