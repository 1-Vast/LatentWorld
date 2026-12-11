"""Which future effects remain unreachable if only the two drug directions can be changed?"""
from pathlib import Path
import json
import numpy as np
import combinations as c
import transport as t


def bound(B,y):
    u,s,_=np.linalg.svd(B,full_matrices=False)
    rank=int(sum(s>s[0]*1e-10)) if len(s) and s[0]>0 else 0
    residual=y-u[:,:rank]@(u[:,:rank].T@y)
    return dict(rank=rank,rmse=c.rmse(residual),fraction_explained=float(1-residual@residual/(y@y)))


def run():
    D,_,_=c.load()
    tab={}
    for budget in ("parallel library","12h hold"):
        x=t.cutoff(D,budget)
        tab[budget]={}
        for l in c.LINES:
            for a in c.PAIRS:
                k=(l,a)
                b,phi=c.inputs(x,k)
                y=D[k][-1]-b[-1]
                e=D[k][-2]-b[-2]
                drug=np.stack([x[l,j][-1] for j in a],axis=1)
                known=e-np.linalg.lstsq(np.stack([x[l,j][-2] for j in a],axis=1),e,rcond=None)[0]@np.stack([x[l,j][-2] for j in a])
                rng=np.random.default_rng(61317)
                null=[bound(drug[rng.permutation(len(y))],y)["fraction_explained"] for _ in range(50)]
                record={"additive_rmse":c.rmse(y),"two_drugs":bound(drug,y),
                        "two_drugs_and_measured_mid_remainder":bound(np.c_[drug,known],y),
                        "two_drugs_and_interaction_features":bound(np.c_[drug,phi[-1]],y),
                        "shuffled_gene_axes_fraction_range":[min(null),max(null)]}
                tab[budget][l+":"+a]=record
    Path("span.json").write_text(json.dumps(tab,indent=2))


if __name__=="__main__":run()
