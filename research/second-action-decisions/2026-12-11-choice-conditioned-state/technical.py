"""Evaluate frozen policies over all cross-arm technical read combinations."""

import argparse
import json
from pathlib import Path

import numpy as np

from choice import PAIR, archive_panel, signed


COMPARE = (
    ("direct_origin_rna_fixed", "common"),
    ("direct_origin_rna_fixed", "direct_origin_native_fixed"),
    ("open", "direct_origin_rna_fixed"),
    ("open", "skip"),
    ("open", "swap_open_displacement"),
    ("origin_plus_innovation_vdc3", "direct_origin"),
    ("origin_plus_innovation_vdc3", "origin_plus_swapped_innovation_vdc3"),
)


def combine(policies, ranges):
    d = {}
    with np.load(policies,allow_pickle=False) as f:
        ids = f["lineage"]
        z = ranges[ids-1]
        held = f["held"]
        stable = (z.min(1)>0)|(z.max(1)<0)
        for a,b in COMPARE:
            a_select, b_select = signed(f[a]), signed(f[b])
            # Sign encoding uses -1 and +1, hence the 1/2 multiplier.
            # One margin is shared across all forecasts of the same lineage.
            delta = np.array([np.mean(.5*(b_select[held==i]-a_select[held==i])) for i in range(len(ids))])
            v = delta[:,None]*z
            bound = np.stack([v.min(1),v.max(1)],axis=1)
            d[f"{a}_vs_{b}"] = dict(regret_delta=float(v.mean()),
                macro_bounds=bound.mean(0).tolist(), changed_held_predictions=int((a_select!=b_select).sum()),
                lineage_bounds={str(k):v.tolist() for k,v in zip(ids,bound)},
                lineages_robust_improved=int((bound[:,1]<-1e-12).sum()),
                lineages_robust_worsened=int((bound[:,0]>1e-12).sum()))
        return dict(all_cross_well_pair_margin_sign_stable=[int(i) for i in ids[stable]], comparisons=d)


def main(panel, result):
    d, matched, _, _, _ = archive_panel(panel)
    rows = np.flatnonzero(d["phase"]==4)
    rows = rows[np.argsort(d["lineage"][rows])]
    a,b = [int(np.flatnonzero(d["action_id"]==m).item()) for m in PAIR]
    observed = d["replicates"][rows]
    gap = observed[:,b,:,None]-observed[:,a,None,:]
    np.testing.assert_allclose(np.diagonal(gap,axis1=1,axis2=2),matched,atol=1e-12,rtol=0)
    gap = gap.reshape(len(rows),-1)
    return {path.parent.name:combine(path,gap) for path in sorted(result.glob("*/policies.npz"))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True,type=Path)
    p.add_argument("--result",required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(main(a.panel,a.result),indent=2,allow_nan=False))
