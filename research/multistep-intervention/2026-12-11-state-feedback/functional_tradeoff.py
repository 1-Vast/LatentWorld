"""Use frozen functional predictions for a prespecified total/relative composition trade-off."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logsumexp

folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path("runs/functional")
out={}
with np.load(folder/"predictions.npz",allow_pickle=False) as f:
    for k in f.files:
        if not k.endswith("_truth"):
            continue
        tag=k[:-6]
        line=tag.rsplit("_",2)[0]
        actual=f[k]
        growth=logsumexp(actual[-1],axis=-1)-logsumexp(actual[0],axis=-1)
        fraction=expit(actual[-1,:,1]-actual[-1,:,0])
        for method in ("constant","age","feedback","frozen","swapped","snapshot","direct","observed_feedback",
                       "observed_snapshot","observed_constant","observed_direct","random"):
            if f"{tag}_{method}" not in f.files:
                continue
            z=f[f"{tag}_{method}"]
            pred_growth=logsumexp(z[-1],axis=-1)-logsumexp(z[0],axis=-1)
            pred_fraction=expit(z[-1,:,1]-z[-1,:,0])
            for lam in (0,.5,1.,2.):
                value=growth+lam*fraction
                expected=pred_growth+lam*pred_fraction
                chosen=np.isclose(expected,expected.min(),atol=1e-10,rtol=0)
                regret=float(value[chosen].mean()-value.min())
                out.setdefault(line,{}).setdefault(method,{}).setdefault(lam,[]).append(regret)
scores={sys:{m:{a:dict(mean_regret=np.mean(v),menus=len(v)) for a,v in a.items()}
             for m,a in sub.items()} for sys,sub in out.items()}
(folder/"tradeoff.json").write_text(json.dumps(scores,indent=2)+"\n")
