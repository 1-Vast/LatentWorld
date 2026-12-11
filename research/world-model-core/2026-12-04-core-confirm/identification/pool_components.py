"""Equal-pool split of forecast error and leave-one-retained-source sensitivity."""
from pathlib import Path
import json
import numpy as np
from pooled import DATA


def main():
    out={}
    for study in ("cuomo","jerber"):
        data=np.load(DATA/(study+".npz"))
        measures={}
        for f in range(5):
            q=np.load(Path("primary")/f"{study}-{f}.npz")
            rows=q["rows"]
            y=data["full"][rows,2]
            g=data["culture"][rows]
            for label in q.files:
                if label=="rows": continue
                dest=measures.setdefault(label,{})
                for s in np.unique(g):
                    r=q[label][g==s]-y[g==s]
                    center=r.mean(0)
                    within=r-center
                    assert np.isclose(np.mean(r*r),np.mean(center**2)+np.mean(within**2))
                    dest[s]=[float(np.sqrt(np.mean(k*k))) for k in (r,center,within)]
        keys=sorted(measures["shared"])
        aligned={k:np.array([v[g] for g in keys]) for k,v in measures.items()}
        oracle=min((k for k in ("start","pool","centered","block_direct","separate")),key=lambda k:aligned[k][:,0].mean())
        diff=aligned["shared"][:,0]-aligned[oracle][:,0]
        loo=(diff.sum()-diff)/(len(diff)-1)
        out[study]={"metrics":["overall RMSE","pool mean RMSE","within-pool deviation RMSE"],
                    "mean":{k:v.mean(0).tolist() for k,v in aligned.items()},
                    "best_reference":oracle,"shared_minus_reference_leave_one_source_out":[float(loo.min()),float(loo.max())]}
    Path("components.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":main()
