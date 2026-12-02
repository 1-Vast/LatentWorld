"""Post-freeze audit of common and differential error; replay each development proposal."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from run import ROUNDS, development, external, two_active, subset, weights, fit_step, step, forecast, metrics, save_json


def archive_rounds(official, data, split, frozen):
    fit = subset(data, np.isin(data["group"],split["fit"]))
    dev = subset(data, np.isin(data["group"],split["dev"]))
    a,b = fit["raw"].astype(float),dev["raw"].astype(float)
    w = weights(fit["group"])
    models, arrays = {}, {}
    errors=[]
    for i,(name,receipt) in enumerate(zip(ROUNDS,frozen["rounds"],strict=True),1):
        proposal=fit_step(name,fit,a,w)
        aa,bb=step(fit,a,proposal),step(dev,b,proposal)
        error=metrics(bb,dev)["rmse"]
        errors.append(abs(error-receipt["candidate"]["rmse"]))
        assert (error<metrics(b,dev)["rmse"]-1e-8)==receipt["accepted"]
        models[i]=dict(update=proposal,incumbent_rounds=[j for j in range(1,i) if frozen["rounds"][j-1]["accepted"]])
        arrays["r"+str(i)]=bb
        if receipt["accepted"]: a,b=aa,bb
    assert max(errors)<1e-10 and len(models)==15
    (official/"all-candidates.pkl").write_bytes(pickle.dumps(models,protocol=4))
    np.savez_compressed(official/"all-development-predictions.npz",**arrays,truth=dev["truth"],group=dev["group"])
    return max(errors)


def main(stage,official):
    frozen=json.loads((official/"freeze.json").read_bytes())
    split=json.loads((official/"parents.json").read_bytes())
    data=development(stage)
    replay=archive_rounds(official,data,split,frozen)
    pair=two_active(stage,split["test"])
    lookup={(key,rep):i for i,(key,rep) in enumerate(zip(data["context"],data["rep"],strict=True))}
    arms = []
    for high in (False,True):
        take=[]
        for key,rep in zip(pair["context"],pair["rep"],strict=True):
            low,hi,line,dose,t=key.split("/")
            take.append(lookup[("/".join((hi if high else low,line,dose,t)),rep)])
        arms.append(subset(data,np.array(take)))
    lower,upper=arms
    np.testing.assert_allclose(upper["truth"]-lower["truth"], pair["truth"],atol=1e-6)
    for arm in arms:
        np.testing.assert_allclose(arm["base"],pair["base"],atol=1e-6)
    # Only read the trusted checkpoint produced by the immediately preceding server job.
    frozen_head=pickle.loads((official/"calibration.pkl").read_bytes())["models"]
    targets=np.stack([arm["truth"] for arm in arms],axis=1).astype(float)
    yhat={"zero":np.zeros_like(targets),
          "historical":np.stack([lower["raw"],upper["raw"]],axis=1).astype(float),
          "selected":np.stack([forecast(arm,frozen_head) for arm in arms],axis=1)}
    out={}
    w=weights(pair["group"])
    for name,pred in yhat.items():
        err=pred-targets
        centroid=err.mean(axis=1)
        diff=err[:,1]-err[:,0]
        total=(err**2).mean(axis=(1,2))
        common=(centroid**2).mean(axis=1)
        differential=(diff**2).mean(axis=1)
        np.testing.assert_allclose(total,common+differential/4,atol=1e-12)
        out[name]=dict(mean_arm_mse=float(w@total),centroid_mse=float(w@common),
                       contrast_mse=float(w@differential),contrast_contribution_to_arm_mse=float(w@differential/4))
    np.savez_compressed(official/"paired-arm-errors.npz",truth=targets,groups=pair["group"],**yhat)
    x=external(stage)
    historical_check={}
    with np.load(stage/"sequence-test.npz") as saved:
        for name,hist in (("truth","y"),("raw","transfer_open"),("direct","transfer_direct"),("raw_restart","transfer_restart")):
            v=saved[hist] if hist=="y" else saved[hist][0]
            delta=float(np.max(abs(x[name]-(v[:,1]-v[:,0]))))
            historical_check[name]=delta
            assert delta<2e-6
    save_json(official/"paired-errors.json",dict(dev_max_score_difference=replay,prior_external_replay=historical_check,
        two_active_scores=out,groups=len(set(pair["group"])),rows=len(targets)))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",type=Path)
    a.add_argument("official",type=Path)
    args=a.parse_args()
    main(args.stage,args.official)

