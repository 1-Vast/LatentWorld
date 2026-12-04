"""Split disjoint measured cells within each sample to audit component precision."""
import json
import sys
from pathlib import Path

import numpy as np

from population import STUDIES, distances, load


def agree(pairs):
    a = sum((left * right).sum() for left, right in pairs)
    b = sum(((left * left) + (right * right)).sum() for left, right in pairs)
    return float(2 * a / b)


def main(root):
    result = {}
    for study in STUDIES:
        panel, cells = load(study)
        rng = np.random.default_rng(13)
        terms = {}
        for fold in range(5):
            fit = np.load(root/f"{study}-{fold}.npz")
            te, ref, m, s, pc, pm, anc = [fit[k] for k in ("test","ref","mean","scale","pc","pc_mean","anchors")]
            half = np.zeros((2,len(te),2,3,129))
            for i, row in enumerate(te):
                for t in (0,1):
                    v = cells[row][t]
                    label = distances(((v-m)/s-pm) @ pc.T, anc).argmin(1)
                    for j, ix in enumerate(np.array_split(rng.permutation(len(v)), 2)):
                        for k in range(3):
                            sub = v[ix[label[ix] == k]]
                            p = len(sub) / len(ix)
                            half[j,i,t,k,0] = p
                            half[j,i,t,k,1:] = sub.sum(0, dtype="f8") / len(ix) - p * ref[t,k]
            p, r = half[...,0], half[...,1:]
            mean = (half[..., :1] * ref[:2] + r).sum(3)
            culture = panel["culture"][te]
            for indicator, measurements in (("proportion",p),("centered_mass",r),("total_RNA",mean)):
                for name, v in (("origin",measurements[:,:,0]),("middle",measurements[:,:,1]),
                                ("first_change",measurements[:,:,1]-measurements[:,:,0])):
                    signal = terms.setdefault(indicator+"_"+name, [])
                    for g in np.unique(culture):
                        values = v[:,culture==g]
                        values = values - values.mean(1,keepdims=True)
                        signal.append(tuple(values))
        result[study] = {k:agree(v) for k,v in terms.items()}
    (root.parent/"measurement.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
