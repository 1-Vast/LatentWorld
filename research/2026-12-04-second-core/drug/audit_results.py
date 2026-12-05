"""Recompute menu risks and temporal scores without calling their evaluation functions."""
from pathlib import Path
import json
import numpy as np
from continuation import prepare,folds,laws

checks=[];archives=0
for f in Path("geometry").glob("*-pred.npz"):
    z=np.load(f);s=json.loads(f.with_name(f.name.replace("-pred.npz",".json")).read_text())
    values={k:[] for k in s["regret"]}
    for tag in sorted({k.split("/")[0] for k in z}):
        y=z[tag+"/truth"]
        for k in values:
            pred=z[tag+"/"+k]
            for t,q in zip(y,pred):
                available=np.isfinite(t)&np.isfinite(q)
                if available.sum()<2:continue
                yy=t[available];qq=q[available]
                best=np.isclose(qq,qq.max(),atol=1e-10,rtol=0)
                values[k].append(float(yy.max()-yy[best].mean()))
    for k,v in values.items():
        assert len(v)==s["counts"][k]
        checks.append(abs(s["regret"][k]-np.mean(v)))
    archives+=1

for name,key in (("cont64","scores"),("cont2048","scores"),("action2048","mean")):
    z=np.load(name+"-pred.npz");scores=json.loads(Path(name+".json").read_text())[key]
    for model,expected in scores.items():
        gathered={}
        for k in range(4):
            p=f"{k}/";drug=z[p+"drug"];q=z[p+model]
            if "swapped errors" in model:e=q
            else:
                y=z[p+("mid" if model.startswith("24 h prediction") else "truth")]
                e=np.linalg.norm(q-y,axis=1)/np.sqrt(q.shape[-1])
                if "wrong chemical" in model:e=np.where(z[p+"legal"],e,np.nan)
            for u,v in zip(drug,e):
                if np.isfinite(v):gathered.setdefault(u,[]).append(v)
        checks.append(abs(expected-np.mean([np.mean(v) for v in gathered.values()])))
    archives+=1

d=prepare("continuation-axis.npz");tr,te=folds(d[5])[0]
sel={"shared time":"48.0/0.3","direct nonlinear":.3}
def open_outputs(ds):
    return {k:z for (k,_),z in laws(ds,tr,te,selection=sel) if k in ("shared time","direct nonlinear","24 h prediction")}
q=open_outputs(d);modified=[a.copy() for a in d]
modified[3][te]=100.;modified[4][te]=-200.
r=open_outputs(modified)
leak=max(np.max(np.abs(q[k]-r[k])) for k in q)
assert max(checks)<2e-8 and leak==0
out=dict(archives=archives,scalar_scores=len(checks),max_score_error=float(max(checks)),held_target_poison_error=float(leak),
         tests=Path("tests.log").read_text().strip().splitlines()[-1])
Path("verification.json").write_text(json.dumps(out,indent=2));print(out)
