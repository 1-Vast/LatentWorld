"""Replay the technical-well comparison menu by menu from archived utilities."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def check():
    expected = json.loads(Path("validation.json").read_text())["technical_discovery_vs_confirmation"]["methods"]
    a = np.load("../head/predictions/CHLA9_low.npz", allow_pickle=True)
    raw = {int(k):a["rep"][i] for i,k in enumerate(a["ix"])}
    losses = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i,idx in enumerate(a["ix"]):
        cur, other = raw[int(idx)], raw[int(a["swapped"][i])]
        g, t = str(a["ids"][i]), str(a["stages"][i])
        for j in (0,1,2):
            keep = [k for k in (0,1,2) if k != j]
            scores = dict(own_two_function_wells=cur[:,keep].mean(1),
                          swapped_two_function_wells=other[:,keep].mean(1),
                          observed_RNA=a["own"][i],common=a["shared"][i],
                          origin_direct=a["origin"][i],same_observed_direct=a["same_observed"][i])
            truth = cur[:,j]
            for lane,v in scores.items():
                chosen = np.flatnonzero(abs(v-v.max())<=1e-10)
                losses[lane][g][t].append(float(truth.max()-truth[chosen].mean()))
    differences = []
    for lane in losses:
        r = expected[lane]
        per_group = {g:np.mean([np.mean(v) for v in strata.values()]) for g,strata in losses[lane].items()}
        differences.extend(abs(per_group[g]-r["by_lineage"][g]) for g in per_group)
        differences.append(abs(np.mean(list(per_group.values()))-r["regret"]))
    assert max(differences)<1e-12
    print(json.dumps({"lineage_and_overall_scores_replayed":len(differences),"max_abs_error":max(differences)}))


if __name__ == "__main__":
    check()
