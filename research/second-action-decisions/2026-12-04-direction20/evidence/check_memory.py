"""Cold evaluation from source matrices and saved predictions; no model imports."""
import argparse
import json
from pathlib import Path

import numpy as np


def check(root, source, study):
    manifest=json.loads((root/f"{study}.json").read_text())
    channels=manifest["groups"]
    d=np.load(source/f"{study}.npz")
    observed=d["full"][:,2].astype(float)
    result={k:{} for k in channels}
    seen=[]
    groups_seen=set()
    score_error=[]
    error_endpoint=0.
    pair_count=0
    projected=0.
    for fold in range(5):
        f=np.load(root/f"{study}-{fold}.npz")
        tr,va,te=[f[k] for k in ("train","validation","test")]
        for a,b in ((tr,va),(va,te),(tr,te)):
            assert set(d["culture"][a]).isdisjoint(d["culture"][b])
            assert set(d["donor"][a]).isdisjoint(d["donor"][b])
        assert np.array_equal(te, d[f"test_{fold}"])
        assert np.array_equal(f["culture"],d["culture"][te])
        assert np.array_equal(f["donor"],d["donor"][te])
        error_endpoint=max(error_endpoint,float(np.max(np.abs(observed[te]-f["truth"]))))
        seen.extend(te)
        for group in np.unique(f["culture"]):
            group=str(group)
            assert group not in groups_seen
            groups_seen.add(group)
            members=np.flatnonzero(f["culture"]==group)
            y=observed[te[members]]
            for name in channels:
                if name in f.files:
                    yhat=f[name][members]
                    rmse=np.linalg.norm(yhat-y)/np.sqrt(y.size)
                elif name.endswith("swaps"):
                    family=name.split("_")[0]
                    kind="measured" if name.endswith("measured_swaps") else "s"
                    P=f[f"aux_{family}_proj"]
                    projected=max(projected,np.max(np.abs(P@P-P)),np.max(np.abs(P.T-P)))
                    base=f[f"aux_{family}_b"]
                    raw=f[f"aux_{family}_{kind}"]@P
                    donor=f["donor"]
                    se=[]
                    for pos, idx in enumerate(members):
                        peers=[j for j in members if donor[j]!=donor[idx]]
                        if name=="risk_swaps":
                            pair_count+=len(peers)
                        err=base[idx]-y[pos]+raw[peers]
                        se.append(np.linalg.norm(err)**2/err.size)
                    rmse=np.sqrt(np.mean(se))
                else:
                    raise ValueError(name)
                result[name][group]=float(rmse)
                score_error.append(abs(rmse-channels[name][group]))
    assert len(seen)==len(set(seen))
    avg={name:float(np.mean(list(v.values()))) for name,v in result.items()}
    max_total=max(abs(v-manifest["scores"][k]) for k,v in avg.items())
    assert error_endpoint==0 and max(score_error)<1e-8 and max_total<1e-8
    return dict(histories=len(seen),cultures=len(groups_seen),sources=list(map(str,sorted(groups_seen))),
                test_units_cover_full_panel=len(seen)==len(observed),
                directed_exchange_pairs=pair_count,checked_culture_method_scores=len(score_error),
                max_group_score_difference=float(max(score_error)),max_mean_score_difference=float(max_total),
                max_source_endpoint_difference=error_endpoint,max_orthogonal_projection_error=float(projected),
                primary_scores={k:avg[k] for k in ["risk","risk_zero","risk_swaps","strong_direct","ordinary_steps","rrr"]})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("predictions","source","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    result={study:check(args.predictions,args.source,study) for study in ("cuomo","jerber")}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
