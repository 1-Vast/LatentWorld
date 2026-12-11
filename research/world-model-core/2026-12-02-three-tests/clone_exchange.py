"""Average errors over every other eligible clone as the wrong source at fixed action and time."""
import json
from pathlib import Path
import numpy as np
from codec import fit

ROOT=Path(__file__).resolve().parent


def main():
    with np.load(ROOT/"larry.npz") as f:x,n,roles,ids=[f[k] for k in ("x","count","split","clone")]
    lam=json.loads((ROOT/"clones.json").read_text())["chosen"]["open"]
    def learn(i,j):
        valid=(roles=="train") & (n[:,i]>0) & (n[:,j]>0)
        return fit(x[valid,i],x[valid,j],lam)
    source=[learn(0,k) for k in (1,2)]
    tails=[learn(k,k+2) for k in (1,2)]
    result={}
    for tag,indices in (("paired",[0,3,4]),("complete",list(range(5)))):
        kept=(roles=="test") & np.all(n[:,indices]>0,axis=1)
        origin=x[kept,0]; true_diff=x[kept,3]-x[kept,4]
        mid=[f(origin) for f in source]
        out={}
        for label in ("open","change","measured") if tag=="complete" else ("open","change"):
            a=[x[kept,k] for k in (1,2)] if label=="measured" else mid
            own=[];wrong=[]
            for i in range(len(origin)):
                errors=[]
                for j in range(len(origin)):
                    state=[q[j]+(origin[i]-origin[j] if label=="change" else 0) for q in a]
                    gap=tails[0](state[0])-tails[1](state[1])
                    errors.append(float(np.linalg.norm(gap-true_diff[i])/np.sqrt(gap.size)))
                own.append(errors[i]);wrong.append(float(np.mean(np.delete(errors,i))))
            out[label]=dict(correct=own,all_other_mean=wrong)
        result[tag]=dict(clones=ids[kept].tolist(),estimates=out)
    (ROOT/"clone-exchange.json").write_text(json.dumps(result,indent=2))
    print({k:{u:np.round([np.mean(z["correct"]),np.mean(z["all_other_mean"])],5).tolist() for u,z in v["estimates"].items()} for k,v in result.items()})


if __name__=="__main__":main()
