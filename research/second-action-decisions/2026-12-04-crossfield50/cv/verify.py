"""Independent action-pair enumeration, data isolation and exact coordinate audit."""
import json
import pickle
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from study import load, fit


def enumerate_pairs(d, archive, scores):
    arrs = dict(archive)
    names = list(scores["methods"])
    ix = list(zip(arrs["fold"].tolist(),arrs["i"].tolist(),arrs["j"].tolist()))
    rev = {key:n for n,key in enumerate(ix)}
    record = {name:defaultdict(list) for name in names}
    flips = {name:0 for name in names}
    eligible = 0
    u,v=np.triu_indices(len(d.actions),1)
    for row,(fold,i,j) in enumerate(ix):
        other=rev[fold,j,i]
        e=d.rep[[i,j]].mean(2)
        reality=(e[0,u]-e[0,v])-(e[1,u]-e[1,v])
        stable=[]
        for k in (i,j):
            reps=d.rep[k]
            rank=np.argmax(reps,axis=0)
            unique=(np.abs(reps-reps.max(axis=0))<=1e-10).sum(axis=0)
            stable.append(rank[0] if all(unique==1) and all(rank==rank[0]) else -1)
        a,b=stable
        strict = i<j and a>=0 and b>=0 and a!=b
        eligible += int(strict)
        for name in names:
            p,q=arrs[name][[row,other]]
            error=((p[u]-p[v])-(q[u]-q[v]))-reality
            winners=np.flatnonzero(np.abs(p-p.max())<=1e-10)
            regret=e[0].max()-e[0,winners].mean()
            record[name][(str(d.g[i]),str(d.t[i]))].append((np.mean(error*error),regret))
            if strict:
                flips[name] += int(p[a]-p[b]>1e-10 and q[b]-q[a]>1e-10)
    err=0.;count=0
    for name in names:
        by=defaultdict(list)
        for (g,_),vals in record[name].items():by[g].append(np.mean(vals,axis=0))
        m=np.mean([np.mean(vals,axis=0) for vals in by.values()],axis=0)
        ref=scores["methods"][name]
        err=max(err,abs(np.sqrt(m[0])-ref["rmse"]),abs(m[1]-ref["regret"]))
        assert flips[name]==ref["strict"] and eligible==ref["cases"]
        count+=4
    assert err < 1e-10
    return count,err


def main(root,st):
    from copy import copy
    d=load(st)
    scores=json.loads((root/"summary.json").read_text())
    raw=np.load(root/"predictions.npz")
    count, numerical=enumerate_pairs(d,raw,scores)
    poison=0.; identity=0.; anchors={}; tests=[]; norms=[]
    for p in sorted(root.glob("fold-*.pkl")):
        saved=pickle.load(p.open("rb"))
        tr=saved["train"];pairs=saved["test_pairs"];i,j=pairs.T
        assert not set(d.g[tr])&set(d.g[i])
        altered=copy(d);altered.rep=d.rep.copy()
        altered.rep[np.isin(d.g,np.unique(d.g[i]))]=np.random.default_rng(4901).normal(size=altered.rep[np.isin(d.g,np.unique(d.g[i]))].shape)
        old,base,_=fit(d,tr,pairs)
        did,newbase,_=fit(altered,tr,pairs)
        poison=max(poison,float(np.abs(base-newbase).max()),max(np.abs(old[k]-did[k]).max() for k in old))
        family="replica"; c=saved["config"][family]; T=saved["transforms"][family]
        # Identity: candidate is the full same-kernel direct residual composed with output compression.
        corrected=old["direct"][c]@T
        identity=max(identity,float(np.abs(corrected-old[family][c]).max()))
        E=saved["pick"][family]; a,b=E.T
        for u,v in E:
            key=d.actions[u]+" / "+d.actions[v]
            anchors[key]=anchors.get(key,0)+1
        cond_mean=np.stack([d.rep[tr[d.t[tr]==t]].mean(0) for t in d.t[i]])
        observed=d.rep[i]-cond_mean
        predicted=old["direct"][c,:len(i)]
        for r in range(3):
            t=((observed.sum(2)-observed[:,:,r])/2)
            truth=t[:,a]-t[:,b]
            sample=observed[:,a,r]-observed[:,b,r]
            estimate=predicted[:,a]-predicted[:,b]
            for l,orig in enumerate(i):
                tests.append((int(orig),((truth[l]-estimate[l])**2).mean(),(truth[l]**2).mean(),
                              ((truth[l]-sample[l])**2).mean()))
        norms.append(np.linalg.norm(T,2))
    assert poison<1e-12 and identity<1e-12
    line=[]
    for g in np.unique(d.g):
        rows=[]
        for n in np.unique([v[0] for v in tests if d.g[v[0]]==g]):
            rows.append(np.mean([v[1:] for v in tests if v[0]==n],axis=0))
        if rows:line.append(np.mean(rows,axis=0))
    err,zero,measured=np.mean(line,axis=0)
    return dict(independently_checked_scores=count,score_maxdiff=numerical,
                train_prediction_maxdiff_after_all_test_labels_poison=poison,
                compressed_direct_identity_maxdiff=identity,folds=len(norms),coordinate_operator_max=float(max(norms)),
                named_coordinate_rmse=dict(RNA=float(np.sqrt(err)),common=float(np.sqrt(zero)),extra_replicate=float(np.sqrt(measured))),
                most_frequent_probes=sorted(anchors.items(),key=lambda v:-v[1])[:5])


if __name__=="__main__":
    path=Path(sys.argv[1])
    out={st:main(path/sub,st) for st,sub in (("CHLA9","chla"),("A673","a673"))}
    (path/"verification.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
