"""Cross-replicate test in units of held-menu action contrasts. All fits are already frozen."""
import argparse
import itertools
import json
from pathlib import Path
import pickle
import sys
from collections import defaultdict

import numpy as np


def audit(root):
    sys.path.insert(0,str(root))
    from adapter import specifications
    specs=list(specifications())
    data=np.load(root/"lung.npz")
    changes=data["replicate"][:,1]-data["replicate"][:,0]
    menus=defaultdict(dict)
    for menu,unit,action,utility in json.loads((root/"menus.json").read_text()):
        menus[unit,menu][action]=utility
    terms=defaultdict(list)
    error=0.
    for idx,q in enumerate(itertools.combinations(range(len(changes)),2)):
        with (root/"weights"/f"lung{idx}.pkl").open("rb") as f:
            fold,(wo,_),cols=pickle.load(f)
        saved=np.load(root/"predictions"/f"lung{idx}.npz")
        for j,i in enumerate(q):
            if not np.isfinite(changes[i]).all():continue
            reps=changes[i][:,cols]
            observed=np.zeros((3,len(fold.mean)))
            x=fold.x[i:i+1]
            for k in np.flatnonzero(wo):
                fit=fold.candidate(specs[k])
                observed+=wo[k]*fold.predict(fit,np.repeat(x,3,axis=0),measured=reps)["effect"]
            pred=saved["effect"][j]
            start=saved["skip"][j]
            for (unit,menu),actions in menus.items():
                if unit!=i:continue
                pairs=list(itertools.combinations(sorted(actions),2))
                if not pairs: continue
                a,b=np.array(pairs).T
                r=observed[:,a]-observed[:,b]
                p=pred[a]-pred[b]
                y=np.array([actions[aa]-actions[bb] for aa,bb in pairs])-(start[a]-start[b])
                shared=[]; inferred=[]; identity=[]; same=[]
                for l,h in itertools.combinations(range(3),2):
                    shared.append(np.mean(r[l]*r[h]))
                    inferred.append(np.mean((p-r[l])*(p-r[h])))
                    identity.append(np.mean(p*p-p*(r[l]+r[h])))
                    same.append(.5*np.mean(r[l]**2+r[h]**2))
                gap=np.mean(inferred)-np.mean(shared)
                error=max(error,abs(gap-np.mean(identity)))
                terms[i,menu].append(np.array([np.mean(shared),np.mean(inferred),gap,
                    np.mean(same)-np.mean(shared),np.mean((p-y)**2-y*y),np.mean(p*p)]))
    by_line={}
    for i in sorted(set(k[0] for k in terms)):
        by_line[str(data["lines"][i])]=np.mean([np.mean(v,axis=0) for (j,_),v in terms.items() if i==j],axis=0).tolist()
    return dict(columns=["repeated_signature_cross_product","prediction_cross_error","change_in_cross_error_vs_skip",
        "same_repeat_excess_second_moment","change_in_observed_functional_mse_vs_skip","predicted_correction_second_moment"],
        lines=by_line,mean=np.mean(list(by_line.values()),axis=0).tolist(),n_lines=len(by_line),
        n_menus=len(terms),replicates=3,identity_error=error,
        interpretation="Split cultures of a line and stage. A positive signal may include common measurement structure. Cross-error can be signed. All errors of learned replicate signatures are conditional on a fixed teacher.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    obj=audit(a.archive)
    assert obj["identity_error"]<1e-10 and obj["n_lines"]==4
    a.out.write_text(json.dumps(obj,indent=2,allow_nan=False))
