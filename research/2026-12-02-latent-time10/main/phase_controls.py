"""Fixed-checkpoint follow-up for the extra latent dimension and time direction."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from model import World,fit
from study import macro,query,runroute


def main(args):
    sys.path.insert(0,str(args.core.resolve()))
    from src.world.physical_time import StageClock
    with np.load(args.panel) as a:
        x=a["Cuomo_x"].astype(float)
        group,donor,split=(a["Cuomo_"+k] for k in ("group","donor","split"))
    tr=split=="train"
    ix={k:query(x,group,donor,split==k) for k in ("dev","test")}
    w=World.load(args.run/"weights.npz")
    genes=w.a["genes"];c=w.c
    clock=StageClock.fit(x[tr],[0.,24.,48.,72.],feature_names=genes.tolist(),condition_id="Cuomo")
    def score(world):
        return {part:{route:macro(runroute(world,q,route),q["truth"],q["groups"])
                      for route in ("open","direct")} for part,q in ix.items()}
    def run(cfg):
        return fit(x[tr],group[tr],genes,cfg,clock)
    arms={}
    for gain in (.45,.86):
        for phase in (False,True):
            arms[f"carry{gain}_phase{int(phase)}"]=score(run(replace(c,carry=gain,phase=phase)))
    arms["equal_dim_pca"]=score(run(replace(c,phase=False,rank=c.rank+1)))
    cphase=replace(c,phase=True)
    fitted=run(cphase)
    observed=fitted.a["tangent"]
    rng=np.random.default_rng(74913)
    controls=[]
    for j in range(100):
        perm=rng.permutation(len(genes))
        # The only call to gradient inside fit constructs d(reference RNA)/d(hours).
        # Shuffle only this tensor, preserving its stage geometry and every norm.
        tangent=observed[:,perm]
        with patch.object(np,"gradient",return_value=tangent):
            shuffled=run(cphase)
        np.testing.assert_array_equal(shuffled.a["tangent"],tangent)
        controls.append(score(shuffled))
    summary={}
    for part in ix:
        summary[part]={}
        for route in ("open","direct"):
            scores=np.array([r[part][route][0] for r in controls])
            truth=arms["carry0.86_phase1"][part][route][0]
            summary[part][route]=dict(real=truth,random_at_least_as_good=int((scores<=truth).sum()),
                 n=len(scores),min_q25_median_q75_max=np.quantile(scores,[0,.25,.5,.75,1]).tolist())
    (args.out/"phase-controls.json").write_text(json.dumps(
        dict(arms=arms,shuffle=summary,seed=74913,all_shuffle=controls),indent=2,allow_nan=False)+"\n")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("core","panel","run","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
