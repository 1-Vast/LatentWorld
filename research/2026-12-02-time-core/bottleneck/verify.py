"""Recompute held-out scores against the public archives and earlier production outputs."""
import json
import sys
import numpy as np
import torch

from probe import HERE, PRIOR, PANELS, digest, macro, extract
from src.world.data import Archive
from src.world.trajectory import load_stepper


def static_reconstruction():
    a=Archive(PRIOR/"production/inputs/static.npz","static")
    model,_,stats=load_stepper(PANELS["Jerber"][1])
    out={}
    with torch.no_grad():
        for role in ("train","val","test"):
            s=a.batch(a.indices(role),stats,"cpu")["source"]
            s={k:v[:,:10] for k,v in s.items()}
            z=model.world.initial_state(s)
            err=(model.world.decode(z["z"])-s["x"])
            out[role]=float(err.mean(1).square().mean(1).sqrt().mean())
    return out


def verify(panel,sc,cross_runtime=False):
    p=np.load(HERE/(panel+"-predictions.npz"))
    a,cp=PANELS[panel]
    rows=p["archive_rows"]
    d=np.load(a,allow_pickle=False)
    truth=d["target_x"][rows].mean(2)
    src=d["source_x"][rows[:,0]].mean(1)
    assert np.all(d["split"][rows]=="test") and np.array_equal(p["trajectory"],d["trajectory_id"][rows[:,0]])
    assert np.array_equal(p["group"],d["condition_id" if panel=="sciPlex" else "group_id"][rows[:,0]])
    if panel=="Jerber":
        stats=torch.load(cp,weights_only=True,map_location="cpu")["stats"]
        truth=(truth-stats["mean"])/stats["std"]
        src=(src-stats["mean"])/stats["std"]
    assert np.max(abs(truth-p["truth"]))<2e-6 and np.max(abs(src-p["origin"]))<2e-6
    grouped={}
    for label,reported in sc["matrix"].items():
        errors=np.sqrt(((p[label]-truth)**2).mean(-1))
        grouped[label]={str(g):errors[p["group"]==g].mean(0).tolist() for g in np.unique(p["group"])}
        assert np.allclose(np.mean(list(grouped[label].values()),0),reported,atol=2e-6,rtol=0)
    def scalar_error(k):
        return float(macro(p[k],src,p["group"]))
    assert abs(scalar_error("origin_decoded")-sc["origin_native"])<2e-6
    assert abs(scalar_error("origin_domain")-sc["origin_domain"])<2e-6

    if panel=="Jerber":
        prior=json.loads((PRIOR/"production/artifacts/evaluation.json").read_text())
        baseline=[prior["horizons"][h]["scores"]["direct"]["group_macro_rmse"] for h in ("1","2")]
        native=[prior["horizons"][h]["scores"]["open"]["group_macro_rmse"] for h in ("1","2")]
    else:
        prior=np.load(PRIOR/"drug/predictions.npz")
        pair=np.load(PRIOR/"drug/chain-index.npz")["pairs"][rows[:,0]//2]
        assert np.array_equal(prior["B_well_rows"],pair) and np.array_equal(prior["B_keys"],p["group"])
        assert np.max(abs(prior["B_target"]-truth[:,1]))<2e-6
        baseline=[None,float(macro(prior["B_path_ridge_absolute"],truth[:,1],p["group"]))]
        native=[sc["matrix"]["native"][0],float(macro(prior["B_B_inherit_19_open"],truth[:,1],p["group"]))]
    if not cross_runtime:
        assert np.allclose(native,sc["matrix"]["native"],atol=2e-6,rtol=0)
    # Split total squared latent error into mismatch of the cohort-mean state
    # and remaining within-cohort spread, with one vote per held-out group.
    data=extract(panel,("train","val","test"))
    t=data["split"]=="test"
    errors=data["pz"][t]-data["z"][t,1:]
    groups=data["group"][t]
    w=np.array([1/(len(set(groups))*sum(groups==g)) for g in groups])
    bias=np.sum(errors*w[:,None,None],0)
    mse=(errors**2*w[:,None,None]).sum(0).mean(-1)
    # Fit a latent persistence and unconditional stage benchmark in precisely
    # the same production coordinates; these use only earlier training labels.
    ref=np.broadcast_to(data["z"][data["split"]=="train",1:].mean(0),data["pz"][t].shape)
    states={k:macro(v,data["z"][t,1:],groups).tolist() for k,v in {
        "native":data["pz"][t],"carry":np.repeat(data["z"][t,:1],2,axis=1),"stage_mean":ref}.items()}
    states["bias_share_of_mse"]=(np.mean(bias**2,-1)/mse).tolist()
    return dict(prior_direct=baseline,group_rmse=grouped,latent=states,
                prior_native=native,prior_native_abs_difference=np.abs(np.asarray(native)-sc["matrix"]["native"]).tolist())


if __name__=="__main__":
    results=json.loads((HERE/"scores.json").read_text())
    assert digest(HERE/"development.json")==results["development_sha256"]
    out={p:verify(p,sc,"--cross-runtime" in sys.argv) for p,sc in results["panels"].items()}
    out["static_bag_reconstruction_pbmc_units"]=static_reconstruction()
    (HERE/"checks.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print({p:{k:v for k,v in d.items() if k!="group_rmse"} for p,d in out.items()})
