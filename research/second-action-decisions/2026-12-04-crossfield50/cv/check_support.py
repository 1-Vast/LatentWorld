"""Protection-matched ordinary ridge and equal drug-budget measurement relabellings."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import support
from study import load


def main(root):
    old_predict=support.predictions
    old_select=support.probes
    support.METHODS=(*support.METHODS,"ordinary_protected")
    def protected(q,ordinary,cross,gain,lo,hi):
        values=old_predict(q,ordinary,cross,gain,lo,hi)
        values["ordinary_protected"]=np.clip(q@gain,lo,hi)@ordinary
        return values
    support.predictions=protected
    base=json.loads((root/"support.json").read_text())
    p=np.load(support.PDO)
    pdo=SimpleNamespace(g=p["ids"],t=p["stage"],rep=p["rep"],actions=p["actions"])
    out={}
    for name,d in (("CHLA9",load("CHLA9")),("A673",load("A673")),("PDO",pdo)):
        support.probes=old_select
        obs=support.evaluate(name,d)
        stats={}
        for half,v in obs.items():
            assert all(abs(y-v["rmse"][k])<1e-12 for k,y in base[name][half]["rmse"].items())
            per=np.array(v["origin_rmse"])
            common=per[:,support.METHODS.index("common")]
            ours=per[:,support.METHODS.index("shrink_clip")]
            gain=common**2-ours**2
            stats[half]={"same_protection_ordinary":v["rmse"]["ordinary_protected"],
                         "sources_improve_vs_common":int((ours<common).sum()),"sources":len(ours),
                         "worst_leave_one_mse_gain":float((gain.sum()-gain).min()/(len(gain)-1)),
                         "random":[]}
        for seed in range(32):
            def shuffled(target,edges,kind,rank):
                choice=old_select(target,edges,kind,rank)
                pool=np.unique(edges)
                permutation=dict(zip(pool,np.random.default_rng(10007+seed).permutation(pool)))
                ix={frozenset(pair):i for i,pair in enumerate(edges)}
                return np.array([ix[frozenset((permutation[a],permutation[b]))] for a,b in edges[choice]],int)
            support.probes=shuffled
            rnd=support.evaluate(name,d)
            for half,v in rnd.items():stats[half]["random"].append(v["rmse"]["shrink_clip"])
        for half,v in stats.items():
            arr=v.pop("random")
            v.update(random_mean=float(np.mean(arr)),random_at_least_as_good=int(np.sum(np.array(arr)<=obs[half]["rmse"]["shrink_clip"]+1e-12)),
                     random_n=len(arr),random_unique_scores=len(set(np.round(arr,10))))
        out[name]=stats
        print(name,stats,flush=True)
    (root/"check-support.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
