"""Transfer the locked Cuomo clock recipe to a one-reference-batch WOT design."""
import argparse
import json
from pathlib import Path

import numpy as np
from clock import DEFAULT, fit_clock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wot",type=Path,required=True)
    parser.add_argument("--time",type=Path,required=True)
    parser.add_argument("--phase",type=Path,required=True)
    args=parser.parse_args()
    ledger=json.loads((args.phase/"development.json").read_text())
    config=ledger["rounds"][ledger["selected"]]["config"]
    data=np.load(args.wot)
    out={}
    for path in sorted(args.time.glob("WOT_*_*.npz")):
        if path.stem.endswith("clock"):continue
        condition=path.stem.split("_")[1]
        ix=np.flatnonzero((data["batch"]=="C1") & (data["condition"]==condition))
        it=np.flatnonzero((data["batch"]=="C2") & (data["condition"]==condition))
        train=data["x"][ix[np.argsort(data["days"][ix])]].astype(float)[None]
        test=data["x"][it[np.argsort(data["days"][it])]].astype(float)
        with np.load(path) as a:
            triples=a["triples"]
            np.testing.assert_array_equal(test[triples[:,0]],a["x"])
            np.testing.assert_array_equal(test[triples[:,-1]],a["truth"])
            truth=a["truth"]
            paths=a["tangent_cache_joint_paths"]
            hours=a["dates"][triples[:,0]]*24
            result={}
            snapshots={}
            for name,cfg in (("existing",DEFAULT),("locked",config)):
                clock=fit_clock(train,np.array(["C1"]),cfg)
                p=clock.posterior(a["x"],triples[:,0])
                if name=="existing":
                    np.testing.assert_allclose(p,a["tangent_cache_q"],atol=1e-10,rtol=0)
                prediction=(p[:,:,None]*paths).sum(1)
                hard=paths[np.arange(len(triples)),p.argmax(1)]
                if name=="existing":
                    np.testing.assert_allclose(prediction,a["tangent_pred_joint"],atol=1e-10)
                hot=np.eye(len(p))
                cdf=p.cumsum(1)
                lo=hours[np.argmax(cdf>=.1,axis=1)]
                hi=hours[np.argmax(cdf>=.9,axis=1)]
                values=dict(rmse=((prediction-truth)**2).mean(1)**.5,
                            hard_rmse=((hard-truth)**2).mean(1)**.5,
                            time_mae=abs(p@hours-hours),brier=((p-hot)**2).sum(1),
                            width80=hi-lo,coverage80=(lo<=hours)&(hours<=hi))
                result[name]={k:float(v.mean()) for k,v in values.items()}
                snapshots[name+"_p"]=p
                snapshots[name+"_pred"]=prediction
            np.savez_compressed(args.phase/(path.stem+"-transfer.npz"),truth=truth,hours=hours,**snapshots)
            out[path.stem]=result
    assert len(out)==6
    (args.phase/"transfer.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in out.items():
        print(k, [round(z["rmse"],6) for z in v.values()])


if __name__=="__main__":main()
