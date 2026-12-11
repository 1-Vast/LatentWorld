"""Compare true relatives against unmatched relatives at similar predicted origins."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import native as n


def audit():
    vals={}
    for f in sorted(Path("frozen").glob("*/pred.npz")):
        key=f.parent.name
        group=key.split("-fold")[0]
        n.fc.ROOT,h=n.metadata(key)
        data=np.load(n.fc.ROOT/(key+".npz"))
        a=np.load(f)
        loc={s:i for i,s in enumerate(data["group"])}
        iz=np.array([loc[s] for s in a["ids"]])
        cats=len(a["classes"])
        if "rep" in data:
            u,v=data["rep"][iz].astype(float).transpose(1,0,2)
            left=u/u.sum(1)[:,None]
            right=v/v.sum(1)[:,None]
            t=left[:,:,None]*right[:,None,:]
            t=.5*(t+t.transpose(0,2,1))
        else:
            ns=np.rint(data["y"][iz]*data["future_n"][iz,None])
            left=right=ns/ns.sum(1)[:,None]
            t=ns[:,:,None]*ns[:,None,:]-ns[:,:,None]*np.eye(cats)
            t/=t.sum((1,2))[:,None,None]
        dist=cdist(np.sqrt(a["p"]),np.sqrt(a["p"]),"sqeuclidean")
        np.fill_diagonal(dist,1e6)
        _,mate=linear_sum_assignment(dist)
        assert not (np.arange(len(mate))==mate).any()
        neq=left[:,:,None]*right[mate,None,:]
        bad=.5*(neq+neq.transpose(0,2,1))
        s=vals.setdefault(group,{"true":[],"matched_different":[]})
        for k,v in (("true",t),("matched_different",bad)):
            s[k].extend((n.fc.loss(v,a["native cloud"])-n.fc.loss(v,a["native independent"])).tolist())
    out={}
    for k,by in vals.items():
        actual=np.array(by["true"])
        wrong=np.array(by["matched_different"])
        out[k]={"n":len(actual),"true_delta":float(actual.mean()),"different_delta":float(wrong.mean()),
                "true_minus_reassigned_delta":float((actual-wrong).mean())}
    Path("sibling-check.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    audit()
