"""Audit cross-time fate scoring and biological ownership without using fitted code paths."""
from itertools import permutations, product
from pathlib import Path
import hashlib
import json
from math import factorial,prod
import numpy as np
from nested import extract,folds,predict
from structure import SOURCE


def verify(key,days):
    d=extract(days)
    with np.load(key+"-pred.npz") as z:
        rows=z["groups"];truth=z["actual"]
        assert np.array_equal(d["p"],rows)
        assert np.allclose(truth,d["a"][:,:,None]*d["b"][:,None,:])
        with np.load("replay/"+key+"-pred.npz") as repeated:
            assert set(z.files)==set(repeated.files)
            assert all(np.array_equal(z[k],repeated[k]) for k in z.files)
            exact=len(z.files)
        stats=json.loads(Path(key+".json").read_text())
        scores=stats["scores"]
        maximum=0.
        for mdl,metric in scores.items():
            ll=np.zeros(len(rows))
            for i in range(3):
                for j in range(3):
                    ll-=d["a"][:,i]*d["b"][:,j]*np.log(z[mdl][:,i,j])
            mm=np.mean([ll[rows==g].mean() for g in set(rows)])
            maximum=max(maximum,abs(float(mm)-metric["nll"]))
        assert maximum<1e-12
    fs=folds(rows);error=0.;checks=0
    for f in np.unique(fs):
        tr=np.flatnonzero(fs!=f);te=np.flatnonzero(fs==f)
        assert set(rows[tr]).isdisjoint(rows[te])
        before=predict(d,tr,te)
        changed=dict(d)
        for k in ["m","a","b"]:
            changed[k]=d[k].copy()
            changed[k][te]=np.flip(changed[k][te],axis=1)
        after=predict(changed,tr,te)
        for key2,options in before.items():
            if key2=="measured restart":continue
            for a,b in zip(options,after[key2]):
                checks+=1
                error=max(error,float(np.max(abs(a-b))))
    assert error==0
    sisters=[np.flatnonzero(rows==g) for g in sorted(set(rows)) if (rows==g).sum()>=2]
    exact_permutations=prod(factorial(len(ix)) for ix in sisters)
    contribution=[]
    for ix in sisters:
        v=d["a"][ix]@d["b"][ix].T
        n=len(ix)
        # Mean within-child versus all distinct siblings within this observed parent.
        contribution.append([float(v[np.arange(n),order].mean()-v.sum()/n**2)*n/(n-1)
                             for order in permutations(range(n))])
    obs=np.mean([c[0] for c in contribution])
    if exact_permutations<=1_000_000:
        dist=np.array([np.mean(v) for v in product(*contribution)])
        p=float(np.mean(dist>=obs-1e-12))
    else:
        rng=np.random.default_rng(431)
        dist=np.stack([rng.choice(c,100000) for c in contribution]).mean(0)
        p=float((1+np.sum(dist>=obs-1e-12))/(1+len(dist)))
    return {"score_recalculated_max_error":maximum,"replayed_arrays":exact,"poisoned_open_loop_options":checks,
            "poison_prediction_max_change":error,"time_window":list(days),
            "terminal_fate_agreement_within_child_minus_different_sibling":float(obs),
            "conditional_permutation_one_sided_p":p,"distinct_label_permutations":exact_permutations,
            "sibling_clusters":len(sisters),"posterior_ancestor_counts":[len(i) for i in sisters]}


if __name__=="__main__":
    out={k:verify(k,d) for k,d in [("terminal",(12,15,21,28)),("early",(9,12,15,21))]}
    out["input_sha256"]=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    Path("audit.json").write_text(json.dumps(out,indent=2))
