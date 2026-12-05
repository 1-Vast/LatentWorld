import itertools
import json
from pathlib import Path

import numpy as np


def main():
    new=json.loads(Path("intersection.json").read_text())
    old=json.loads(Path("simulation.json").read_text())
    source=json.loads(Path("source-gate.json").read_text())
    raw=np.load("simulation-predictions.npz")
    changed=np.load("intersection-simulations.npz")
    diff=[]
    for case,res in new["synthetic"].items():
        for i,seed in enumerate(old["seeds"]):
            key=f"{case}_{seed}"
            y=raw[key+"_truth"].reshape(18,8,4).mean(2)
            for name,metrics in res["per_seed"][i].items():
                v=changed[key+"_"+name].reshape(18,8,4,2)
                z=(v[:,:,:,1]-v[:,:,:,0]).mean(2)
                diff.extend([abs(float(np.sqrt(np.mean((y-z)**2)))-metrics["true_unit_rmse"]),
                     abs(float(np.sqrt(np.mean((y.mean(1)-z.mean(1))**2)))-metrics["true_culture_rmse"])])
            ev=res["evidence_per_seed"][i]
            assert ev["rank"]==res["ranks"][i]
            assert min(ev["minimum_coverage"],default=1.)>=.75-1e-10
    perline={}
    for analysis in ("open","measurement"):
        src=np.load(f"lung-gate-{analysis}-predictions.npz")
        rec=json.loads(Path(f"lung-gate-{analysis}-records.json").read_text())
        lines=source["lung_by_line"][analysis]["scores"]["lines"]
        by={}
        for r in rec:
            line=lines.index(r["line"])
            prefix=f"{r['fold']}_{line}_{r['menu']}"
            y=src[prefix+"_labels"];indices=src[prefix+"_ids"]
            for name,t in r["metrics"].items():
                v=src[f"{r['fold']}_{name}"][r["position"],indices]
                gap=(y[:,None]-y)-(v[:,None]-v)
                err=np.sqrt(np.square(gap).sum()/(len(y)*(len(y)-1)))
                pref=np.flatnonzero(np.isclose(v,v.max(),rtol=0,atol=1e-9))
                scores=np.array([err,y.max()-np.mean(y[pref]),np.mean(np.abs(y[pref]-y.max())<=1e-10)])
                diff.extend(abs(scores-t))
                by.setdefault((r['line'],name),[]).append(scores)
        if analysis=='open':
            perline={li:dict(zip(("contrast_rmse","regret","hit"),(np.mean(by[li,"open"],axis=0)-np.mean(by[li,"common"],axis=0)).tolist())) for li in lines}
    assert max(diff)<1e-10
    d=np.array([v["contrast_rmse"] for v in perline.values()])
    reg=np.array([v["regret"] for v in perline.values()])
    signs=np.array(list(itertools.product((-1,1),repeat=6)))
    def describe(x):
        return dict(improved=int((x < -1e-12).sum()),worse=int((x>1e-12).sum()),unchanged=int((np.abs(x)<=1e-12).sum()),
                    signflip_p_descriptive=float(np.mean((signs@x)/len(x)<=x.mean()+1e-12)))
    val=dict(checks=len(diff),max_abs_difference=max(diff),lung_correct_minus_common_by_line=perline,
        line_contrast_changes=describe(d),line_regret_changes=describe(reg))
    Path("intersection-verification.json").write_text(json.dumps(val,indent=2))
    print(val)


if __name__=="__main__":main()
