"""Re-evaluate the unchanged StageClock and hard/uniform route on identical paths."""
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest


def audit(name):
    path=Path("projected")/name
    summary=json.loads((path/"summary.json").read_text())
    by_group={}
    for key in summary["fits"]:
        fold=np.load(path/f"fold{key}-projected.npz")
        paths=fold["candidate_predictions"];logit=fold["evidence"][0]
        prob=softmax(logit,axis=1)
        forecasts=dict(soft=np.einsum("nk,nkhg->nhg",prob,paths),
                       hard=paths[np.arange(len(paths)),logit.argmax(1)],uniform=paths.mean(1))
        for group in np.unique(fold["groups"]):
            index=fold["groups"]==group
            assert str(group) not in by_group
            by_group[str(group)]={k:np.linalg.norm(p[index]-fold["truth"][index],axis=-1).mean(0).tolist()
                                     for k,p in forecasts.items()}
            gene_count=fold["truth"].shape[-1]
            by_group[str(group)]={k:(np.array(v)/np.sqrt(gene_count)).tolist()
                                  for k,v in by_group[str(group)].items()}
    pooled={k:np.mean([v[k] for v in by_group.values()],axis=0).tolist() for k in forecasts}
    comparisons={}
    for other in ("uniform","hard"):
        delta=np.array([v["soft"][1]-v[other][1] for v in by_group.values()])
        bootstrap=np.random.default_rng(12044).choice(delta,(50000,len(delta))).mean(1)
        useful=delta[np.abs(delta)>1e-5]
        sign=binomtest(int(sum(useful<0)),len(useful),.5).pvalue if len(useful) else None
        symmetry_p=None
        if len(delta)<=14:
            directions=2*((np.arange(2**len(delta))[:,None]>>np.arange(len(delta)))%2)-1
            permutation=np.abs(directions @ delta)
            symmetry_p=np.mean(permutation>=abs(delta.sum())-1e-13)
        comparisons[other]=dict(mean=delta.mean(),ci=np.quantile(bootstrap,[.025,.975]).tolist(),
                       wins_at_1e_5=int(sum(useful<0)),losses_at_1e_5=int(sum(useful>0)),
                       exact_sign_two_sided=sign,exact_sign_flip_mean_two_sided=symmetry_p)
    return dict(n=len(by_group),candidates=paths.shape[1],scores=pooled,comparisons= comparisons,per_group=by_group)


if __name__=="__main__":
    results={k:audit(k) for k in ("strober","tcell","tcell4","sleep","rat","late","cuomo")}
    Path("adapter-evidence.json").write_text(json.dumps(results,indent=2))
    for name,v in results.items(): print(name,{k:round(s[1],5) for k,s in v["scores"].items()},v["comparisons"])
