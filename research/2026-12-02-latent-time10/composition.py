"""Locate the matched two-step vs direct difference inside the frozen latent operators."""
import argparse
import json
from pathlib import Path

import numpy as np
from verify_main import encode, decode, probability, read_npz


def geometry(run):
    with np.load(run/"weights.npz",allow_pickle=False) as a:
        weights={k:a[k] for k in a}
    weights["config"]=json.loads(str(weights["config"]))
    c=weights["config"]
    held=read_npz(run/"test.npz")
    dev=read_npz(run/"development.npz")
    def inspect(d):
        x=d["source"]; y=d["truth"]; groups=d["groups"]
        p=probability(weights,x)
        computed = {route:np.zeros_like(y) for route in ("open","direct")}
        latent = {}
        for s in range(2):
            origin,side=encode(weights,x,s)
            first,second=weights["map1"][s:s+2]
            short=first@second
            long=weights["map2"][s]
            # Multiplication combines the two fitted operators; a matrix acts on a row state on the right.
            dz=origin@(short-long)
            latent[str(s)]={"day":s,"frobenius_relative_to_long_map":float(np.linalg.norm(short-long)/np.linalg.norm(long)),
                            "applied_state_rms_difference":float(np.sqrt(np.mean(dz**2))),
                            "future_latent_rms_direct":float(np.sqrt(np.square(origin@long).mean()))}
            side_once=side*c["tail"]**2
            np.testing.assert_allclose(side*c["tail"]*c["tail"],side_once,rtol=1e-12,atol=1e-14)
            for route,m in (("open",short),("direct",long)):
                branch=decode(weights,(origin@m,side_once),s+2)
                computed[route]+=p[:,s,None]*branch
        diff=computed["open"]-computed["direct"]
        resid=computed["direct"]-y
        def describe(keep):
            rr=resid[keep]
            dd=diff[keep]
            quadratic=float(np.mean(dd**2))
            alignment=float(2*np.mean(rr*dd))
            contrast=float(np.mean((rr+dd)**2)-np.mean(rr**2))
            np.testing.assert_allclose(contrast,quadratic+alignment,atol=1e-14,rtol=0)
            rmse_change=float(np.mean(np.sqrt(np.mean((rr+dd)**2,1))-np.sqrt(np.mean(rr**2,1))))
            return {"rows":int(keep.sum()),"composition_minus_direct_rmse":rmse_change,
                    "composition_minus_direct_mse":contrast,"difference_squared":quadratic,
                    "twice_direct_error_times_difference":alignment}
        by={str(g):describe(groups==g) for g in np.unique(groups)}
        macro={k:float(np.mean([stats[k] for stats in by.values()])) for k in next(iter(by.values())) if k!="rows"}
        by_start={str(s):{str(g):describe((groups==g)&(d["actual"]==s)) for g in np.unique(groups)}
                  for s in (0,1)}
        return dict(latent=latent,by_culture=by,macro=macro,by_culture_and_true_start=by_start),computed
    development,_=inspect(dev)
    test,computed=inspect(held)
    deltas={}
    for route,key in (("open","open"),("direct","direct_same")):
        pred=computed[route]
        deltas[route]=float(np.max(abs(pred-held[key])))
        np.testing.assert_allclose(pred,held[key],rtol=1e-10,atol=1e-10)
    return dict(interpretation="Frozen, same-configuration 48 h operator versus two 24 h operators. No additional models selected.",
                units="MSE is the equal-culture mean of per-gene squared errors. RMSE averages query roots before cultures.",
                shared="origin weights, initial residuals, tail attenuation, final reference and decoder",
                development=development,test=test,max_prediction_replay_error=deltas)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    out=geometry(args.run)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(out["test"]["macro"]))
