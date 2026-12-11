import json
from pathlib import Path

import numpy as np

def main():
    f=json.loads(Path("simulation.json").read_text())
    arrays=np.load("simulation-predictions.npz")
    errors=[]
    passes={}
    for case,results in f["cases"].items():
        passthrough=0
        for rowid,seed in enumerate(f["seeds"]):
            key=f"{case}_{seed}"
            # Axes are culture, unit within culture, factual second action,
            # and independent replicate. Both possible actions are predicted.
            y=arrays[key+"_truth"].reshape(18,8,2,2).mean((2,3))
            if case in ("common_only","predictable_irrelevant"):
                assert np.allclose(y,-.10)
            stats={}
            for name,claimed in results["per_seed"][rowid].items():
                raw=arrays[key+"_"+name].reshape(18,8,2,2,2)
                q=(raw[...,1]-raw[...,0]).mean((2,3))
                mse=np.sqrt(((q-y)**2).mean())
                mean=np.sqrt(((q.mean(1)-y.mean(1))**2).mean())
                errors.extend([abs(mse-claimed["true_unit_rmse"]),abs(mean-claimed["true_culture_rmse"])])
                stats[name]=mse
            passthrough+=int(all(stats["open"]<stats[k] for k in ("common","within_wrong","direct")))
        passes[case]=passthrough
    # When the latent measurements are an invertible noiseless linear change
    # of basis, two unregularized least-squares stages can represent the same
    # fitted prediction as a same-information unregularized direct estimator.
    rng=np.random.default_rng(301)
    x=np.column_stack([np.ones(110),rng.normal(size=(110,3))])
    A=np.array([[1.,0,0,0],[0,2,.1,-.2],[0,-.25,1.1,.15],[0,.1,.2,.7]])
    state=x@A
    y=state@np.array([.2,.45,-.15,.3])+rng.normal(0,.15,110)
    a=np.linalg.lstsq(x[:60],state[:60],rcond=None)[0]
    b=np.linalg.lstsq(state[:60],y[:60],rcond=None)[0]
    d=np.linalg.lstsq(x[:60],y[:60],rcond=None)[0]
    equal=float(np.max(np.abs((x[60:]@a)@b-x[60:]@d)))
    assert max(errors)<1e-10 and equal<1e-12
    res=dict(independent_error_checks=len(errors),max_difference=max(errors),seeds_passing_three_controls=passes,
             full_rank_OLS_max_held_difference=equal,known_linear_rank=int(np.linalg.matrix_rank(A)))
    Path("simulation-verification.json").write_text(json.dumps(res,indent=2))
    print(res)


if __name__=="__main__":main()
