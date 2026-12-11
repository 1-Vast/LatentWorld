"""Re-score saved observations and check open/updated state reuse."""
import json
from pathlib import Path
import sys

import numpy as np


def run(path):
    scores=json.loads((path/"scores.json").read_text())
    data=json.loads((path/"predictions.json").read_text())
    rows=data["rows"]
    groups={}
    cuts={}
    for j,r in enumerate(rows):
        assert r["last_recent_h"]<r["cut"]<r["action_start"]<=r["target"]
        k=(r["plate"],r["decision"],r["horizon"],r["role"])
        groups.setdefault(k,[]).append(j)
        cuts.setdefault((r["plate"],r["decision"],r["well"]),[]).append(j)
    labels={k:np.array([r[k] for r in rows]) for k in ("actual","corrected","initial","recent")}
    errors=[]
    checked=0
    allocation=0
    for budget,summary in scores["evaluation"].items():
        for model,v in data["saved_states"][budget].items():
            tau=scores["fits"][budget][model]["tau"] or np.inf
            np.testing.assert_allclose(np.array(v),np.array([
                r["initial"]*np.exp(-r["cut"]/tau) if budget=="open" else
                (r["initial"]*np.exp(-r["cut"]/tau)+r["recent"])/2
                for r in rows]),atol=1e-13,rtol=0)
            for ids in cuts.values():
                assert all(v[j]==v[ids[0]] for j in ids)
                checked+=len(ids)>1
        for plate,p in summary["by_plate"].items():
            blocks=[ids for key,ids in groups.items() if key[0]==plate]
            for method,d in p["models"].items():
                pred=np.array(data["forecasts"][budget][method])
                for target,key in (("raw","actual"),("author","corrected")):
                    group_errors=[pred[i]-labels[key][i] for i in blocks]
                    ordinary=np.sqrt(np.mean([np.mean(e**2) for e in group_errors]))
                    centered=np.sqrt(np.mean([np.var(e) for e in group_errors]))
                    errors.extend([abs(ordinary-d[target]["rmse"]),abs(centered-d[target]["within_arm_rmse"])])
            xkey="initial" if budget=="open" else "recent"
            for item in p["contrasts"]:
                pair=(plate,item["decision"],item["horizon"])
                both=[groups[pair+(a,)] for a in (0,1)]
                ids=np.concatenate(both)
                mask=labels[xkey][ids]>summary["threshold"]
                blocks=[np.array(i) for i in both]
                actuals=[labels["actual"][i] for i in blocks]
                high=[labels[xkey][i]>summary["threshold"] for i in blocks]
                d=[y[m].mean()-y[~m].mean() for y,m in zip(actuals,high)]
                truth=d[1]-d[0]
                errors.append(abs(truth-item["raw"]))
                for method,q in item["predicted_shared"].items():
                    full=np.array(data["branches"][budget][method])[ids]
                    reconstructed=full[mask].mean()-full[~mask].mean()
                    errors.append(abs(reconstructed-q))
                    if abs(q)<1e-12:
                        loss=abs(truth)/4
                    else:
                        loss=abs(truth)/2 if q*truth<0 else 0
                    errors.append(abs(loss-item["raw_ranking_regret"][method]))
                    allocation+=1
    largest=max(errors)
    assert largest<1e-12
    return dict(scores_recomputed=len(errors),reused_states_checked=checked,allocation_recomputed=allocation,
                largest_error=largest)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
