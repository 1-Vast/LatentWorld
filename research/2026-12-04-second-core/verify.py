"""Recompute archived scores directly from the full server predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np


def equal_groups(loss,groups):
    u=np.unique(groups)
    return np.mean([loss[groups==s].mean() for s in u])


def verify(root):
    checks=[]; digests={}
    for path in sorted(root.glob("*-predictions.npz"))+sorted(root.glob("*-memory.npz")):
        is_memory=path.stem.endswith("-memory"); name=path.stem.rsplit("-",1)[0]
        ds=np.load(root/(name+".npz")); lookup=dict(zip(ds["ids"].astype(str),ds["groups"].astype(str)))
        report=json.loads((root/(name+("-memory.json" if is_memory else "-score.json"))).read_text())
        summary=report["NLL" if is_memory else "scores"]
        data=np.load(path); folds=sorted({k.split("/")[0] for k in data.files}); groups=[]
        losses={k:[] for k in summary}
        for fold in folds:
            idx=data[fold+"/truth"];groups.extend(lookup[u] for u in data[fold+"/ids"].astype(str))
            i,j=np.indices(idx.shape)
            for k in summary:
                pred=data[fold+"/"+k]
                assert np.isfinite(pred).all() and (pred>=-1e-14).all()
                assert np.max(abs(pred.sum(-1)-1))<3e-6
                losses[k].extend(-np.log(np.maximum(pred[i,j,idx],1e-14)).mean(1))
        for k in summary:
            checks.append(float(abs(equal_groups(np.array(losses[k]),np.array(groups))-summary[k])))
        digests[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    for folder, forecast_suffix, report_suffix, info, grp in (
        ("atlas","-pred.npz","-atlas.json","mean_RMSE","group"),
        ("bridge","-forecasts.npz","-result.json","RMSE","units")):
        for path in sorted((root/folder).glob("*"+forecast_suffix)):
            name=path.name.removesuffix(forecast_suffix)
            summary=json.loads((path.parent/(name+report_suffix)).read_text())[info]
            data=np.load(path);folds=sorted({k.split("/")[0] for k in data.files})
            groups=np.concatenate([data[k+"/"+grp] for k in folds])
            for method,score in summary.items():
                losses=[]
                for fold in folds:
                    target="mid-truth" if method=="midpoint" else "truth"
                    err=data[fold+"/"+method]-data[fold+"/"+target]
                    losses.extend(np.linalg.norm(err,axis=1)/np.sqrt(err.shape[1]))
                checks.append(float(abs(equal_groups(np.array(losses),groups)-score)))
            digests[folder+"/"+path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(checks)>100 and max(checks)<1e-9, (len(checks),max(checks))
    out={"scores":len(checks),"archives":len(digests),"max_abs_difference":max(checks),"sha256":digests}
    (root/"replay.json").write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!="sha256"})


if __name__=="__main__":
    verify(Path(__file__).resolve().parent)
