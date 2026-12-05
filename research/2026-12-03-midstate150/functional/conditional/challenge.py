import json
from pathlib import Path

import numpy as np

from method import ConditionalStudy
from conjunctive import ConjunctiveStudy
from rounds import direct
from simulation import CASES,generator,permutation,score


FRESH=(701,719,743,769,811,829,853,877)
PROXY="origin_nonlinear_proxy"


def run():
    frozen=json.loads(Path("../frozen.json").read_text())
    cfg=frozen["world"]
    direct_cfg=frozen["direct"]["candidate"]
    result={}
    arrays={}
    for case in (*CASES,PROXY):
        rows=[]
        for seed in FRESH:
            p,eff,unit,plates=generator("visible_interaction" if case==PROXY else case,seed)
            if case==PROXY:
                g=p.x[:,0]-8
                d=.55*g
                direct_effect=-.10+.4*d+1.1*d*g
                p.y=p.y+(p.a-.5)*(direct_effect-eff)
                eff=direct_effect
            p.matched_unit=unit;p.repeat_index=np.arange(len(unit))%2
            base=ConjunctiveStudy(p)
            added=ConditionalStudy(p)
            old=base.fit(cfg,p.dev)
            new=added.fit(cfg,p.dev)
            w=permutation(plates,unit,False);b=permutation(plates,unit,True)
            preds=dict(common=old.common,old=old.open,new=new.open,within_wrong=new.deploy(new.open_z[w]),
                 other_culture=new.deploy(new.open_z[b]),restart=new.measured,
                 direct=direct(base,direct_cfg,p.dev))
            row=dict(seed=seed,old_rank=base.info["rank"],new_rank=added.info["rank"],check=added.info["rescue"],
                     metrics={name:score(p,q,eff,unit,plates) for name,q in preds.items()})
            rows.append(row)
            for name,v in preds.items():arrays[f"{case}_{seed}_{name}"]=v[p.held]
            arrays[f"{case}_{seed}_truth"]=eff[p.held]
        mean={m:{k:float(np.mean([r["metrics"][m][k] for r in rows])) for k in rows[0]["metrics"][m]} for m in rows[0]["metrics"]}
        result[case]=dict(mean=mean,records=rows,old_open=sum(r["old_rank"]>0 for r in rows),
            new_open=sum(r["new_rank"]>0 for r in rows),rescue_only=sum(r["old_rank"]==0 and r["new_rank"] for r in rows))
    z=result["visible_interaction"]
    neg=("common_only","predictable_irrelevant","hidden_relevant","origin_effect_only",PROXY)
    delta=z["mean"]["old"]["true_unit_rmse"]-z["mean"]["new"]["true_unit_rmse"]
    keep_linear=all(b["new_rank"]>=b["old_rank"] for b in result["visible_relevant"]["records"])
    passes=z["rescue_only"]>=1 and delta>=.01 and keep_linear and not any(result[k]["rescue_only"] for k in neg)
    summary=dict(prespecified_pass=bool(passes),nonlinear_improvement=delta,cases=result)
    Path("result.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed("predictions.npz",**arrays)
    for k,r in result.items():
        print(k,r["old_open"],r["new_open"], *(round(r["mean"][q]["true_unit_rmse"],5) for q in ("old","new","common","direct")),flush=True)
    print("prespecified_pass",passes)


if __name__=="__main__":run()
