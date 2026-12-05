"""Replay archived branch deltas, development choices, and the frozen common-response diagnostic."""
from pathlib import Path
import sys
import hashlib
import itertools
import json
import numpy as np


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rmse(p,y):
    return np.mean(np.sqrt(np.mean((p-y)**2,axis=-1)))


def main(root):
    iris=root/"iris"
    lock=json.loads((iris/"development.json").read_text())
    data=np.load(iris/"development_predictions.npz")
    errors=[]
    for ix,fold in lock["folds"].items():
        path=[]
        best=fold["log"][0]["before"]
        for rec in fold["log"]:
            n=rec["round"]
            value=np.mean([rmse(data[f"f{ix}_r{n}_v{g}"],data[f"f{ix}_truth_v{g}"]) for g in fold["valid"]])
            errors.extend([abs(value-rec["candidate"]),abs(best-rec["before"])])
            if value<best-1e-8:
                path.append(n-1)
                best=value
            assert bool(n-1 in path)==rec["accepted"]
        assert path==fold["path"]
    scores=json.loads((iris/"test.json").read_text())
    assert scores["lock_sha"]==sha(iris/"development.json")
    ar=np.load(iris/"test_predictions.npz")
    guard_iris=[]
    cycles=[]
    for ix,fold in lock["folds"].items():
        offset=0
        for g in fold["test"]:
            key=f"g{g}"
            y=ar[key+"_truth"]
            r=next(r for r in scores["rows"] if r["prefix"]==g)
            for lab,value in r["scores"].items():
                errors.append(abs(rmse(ar[key+"_"+lab],y)-value))
            guard_iris.append(float(rmse(ar[key+"_calibrated_common"]+ar[key+"_open"]-ar[key+"_no_state"],y)))
            n=int((1+np.sqrt(1+8*len(y)))/2)
            i,j=np.array(list(itertools.combinations(range(n),2))).T
            p=ar[f"f{ix}_open_endpoints"][offset:offset+n]
            cycles.append(float(np.max(abs((p[i]-p[j])-ar[key+"_open"]))))
            offset+=n
    sens=json.loads((root/"sensitivity/scores.json").read_text())
    assert sens["parent_sha"]==scores["lock_sha"]
    b=np.load(root/"sensitivity/predictions.npz")
    for r in sens["rows"]:
        k=f"f{r['fold']}_g{r['prefix']}"
        for lab,v in r["scores"].items():
            errors.append(abs(rmse(b[k+"_"+lab],b[k+"_truth"])-v))
    ext=json.loads((root/"wm989/scores.json").read_text())
    assert ext["lock_sha"]==scores["lock_sha"]
    b=np.load(root/"wm989/predictions.npz")
    guard_wm=[]
    for j,path in enumerate(ext["paths"]):
        tags=[s[:-6] for s in b.files if s.startswith(f"p{j}_") and s.endswith("_truth")]
        for lab,v in path["means"].items():
            pred=np.vstack([b[k+"_"+lab] for k in tags])
            truth=np.vstack([b[k+"_truth"] for k in tags])
            errors.append(abs(rmse(pred,truth)-v))
        guarded=np.vstack([b[k+"_common"]+b[k+"_transfer"]-b[k+"_no_state"] for k in tags])
        guard_wm.append(float(rmse(guarded,truth)))
    assert max(errors+cycles)<1e-12
    files=list(root.glob("*/*.npz"))+list((iris/"compiled").glob("*.pt"))
    files+=[iris/"development.json",root/"sensitivity/development.json"]
    summary=dict(max_scalar_discrepancy=max(errors),max_endpoint_contrast_discrepancy=max(cycles),
                 iris_posthoc_protected_common=float(np.mean(guard_iris)),external_posthoc_protected_common=float(np.mean(guard_wm)),
                 external_protected_by_path=guard_wm,iris_protected_by_prefix=guard_iris,
                 all_metrics_checked=len(errors),decisions_checked=90,
                 compiled=json.loads((iris/"compiled/audit.json").read_text()),
                 files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)})
    (root/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("files","compiled")}))
if __name__=="__main__":
    main(Path(sys.argv[1]))
