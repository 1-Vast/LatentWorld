"""After model lock, compare held predictions with independent terminal subsamples."""
import argparse
import json
from pathlib import Path

import numpy as np


def interval(x):
    rng=np.random.default_rng(6118)
    sample=rng.choice(x,(5000,len(x)),replace=True).mean(1)
    return dict(mean=float(x.mean()),descriptor_ci95=np.quantile(sample,[.025,.975]).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells",type=Path,required=True)
    parser.add_argument("--clones",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    methods=("open","direct","direct_matched","v4_stage","ridge")
    with np.load(a.cells) as f:
        x,row,stage,ids,counts=[f[k] for k in ("x","row","stage","clone","counts")]
    adm=np.flatnonzero((counts[:,0]>0)&(counts[:,3:5].min(1)>=2))
    assert len(adm)==11
    predictions={}
    for fold in range(5):
        with np.load(a.clones/f"fold{fold}/test.npz") as f:
            for k,i in enumerate(f["ids"]):
                assert int(i) not in predictions
                predictions[int(i)]={m:f[m][k].copy() for m in ("common","y",*methods)}
    rng=np.random.default_rng(50193)
    covariance=[]
    recovered={m:[] for m in methods}
    for i in adm:
        model=predictions[int(ids[i])]
        ref=model["common"]
        indices=[np.flatnonzero((row==i)&(stage==s)) for s in (3,4)]
        np.testing.assert_allclose(x[indices[0]].mean(0)-x[indices[1]].mean(0),model["y"],atol=2e-7)
        centered_a,centered_b=[],[]
        for _ in range(200):
            pieces=[np.array_split(rng.permutation(ix),2) for ix in indices]
            for j,result in enumerate((centered_a,centered_b)):
                result.append(x[pieces[0][j]].mean(0)-x[pieces[1][j]].mean(0)-ref)
        h1,h2=np.stack(centered_a),np.stack(centered_b)
        covariance.append(float(np.mean(h1*h2)))
        for m in methods:
            p=model[m]-ref
            gain=np.mean((h1+h2)*p-p*p)
            # Half-sample MSE improvements reduce to exactly the same quantity.
            check=.5*np.mean(h1*h1-(h1-p)**2+h2*h2-(h2-p)**2)
            np.testing.assert_allclose(gain,check,atol=1e-10)
            recovered[m].append(float(gain))
    cov=np.asarray(covariance)
    result=dict(n=len(adm),draws_per_clone=200,eligible_clones=ids[adm].tolist(),
                d2_single_cells=int(np.sum(counts[adm,0]==1)),
                terminal_cross_product=interval(cov),
                gain_over_train_mean_mse={m:interval(np.asarray(v)) for m,v in recovered.items()},
                per_unit=dict(terminal_cross_product=covariance,**recovered))
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["terminal_cross_product"],result["gain_over_train_mean_mse"]["open"])


if __name__=="__main__":
    main()
