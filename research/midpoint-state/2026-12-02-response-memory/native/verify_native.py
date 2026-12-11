"""Independent reconstruction of native-source truth, selection and matched errors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run","archive","checkpoint","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    scores=json.loads((args.run/"scores.json").read_text())
    with np.load(args.run/"arrays.npz",allow_pickle=False) as tmp:
        arrays={k:tmp[k] for k in tmp.files}
    stats=torch.load(args.checkpoint,map_location="cpu",weights_only=True)["stats"]
    mu,sd=np.array(stats["mean"]),np.array(stats["std"])
    with np.load(args.archive,allow_pickle=False) as source:
        assert source["target_valid"].all() and source["target_observed"].all()
        paths={str(k):i for i,k in enumerate(source["trajectory_id"]) if source["step_index"][i]==1}
        for a,label in (("dev","val"),("test","test")):
            ix=[paths[str(k)] for k in arrays[a+"_paths"]]
            assert (source["split"][ix]==label).all()
            np.testing.assert_array_equal(arrays[a+"_ids"],source["group_id"][ix])
            y=((source["target_x"][ix].astype(float)-mu)/sd).mean(1)
            np.testing.assert_allclose(arrays["dev_truth" if a=="dev" else "y"],y,atol=4e-6,rtol=1e-6)
        ix=(source["step_index"]==1)&(source["split"]=="train")
        group=source["group_id"][ix]
        train_y=((source["target_x"][ix].astype(float)-mu)/sd).mean(1)
        train_mean=np.array([train_y[group==i].mean(0) for i in np.unique(group)]).mean(0)
        np.testing.assert_allclose(arrays["common"],np.broadcast_to(train_mean,arrays["common"].shape),atol=4e-6)
    ids=arrays["dev_ids"]
    results={}
    for k in scores["development"]:
        e=np.sqrt(np.square(arrays["dev_"+k].astype(float)-arrays["dev_truth"]).mean(1))
        results[k]=np.mean([e[ids==g].mean() for g in np.unique(ids)])
        np.testing.assert_allclose(results[k],scores["development"][k],atol=5e-7)
    assert min(results,key=results.get)==scores["winner"]
    y=arrays["y"].astype(float)
    errors={}
    for k in scores["rmse"]:
        pred=arrays[k].astype(float)
        if pred.ndim==3:
            for i in range(len(y)):
                np.testing.assert_allclose(pred[i,i],arrays["selected"][i],atol=2e-6)
            e=np.sqrt(np.square(pred-y[:,None]).mean(-1))
            errors[k]=np.array([np.delete(e[i],i).mean() for i in range(len(y))])
        else:
            errors[k]=np.sqrt(np.square(pred-y).mean(1))
        np.testing.assert_allclose(errors[k].mean(),scores["rmse"][k],atol=4e-7)
    for k in scores["paired"]:
        d=errors["selected"]-errors[k]
        boots=d[np.random.default_rng(19).integers(len(d),size=(5000,len(d)))].mean(1)
        np.testing.assert_allclose(d.mean(),scores["paired"][k]["delta"],atol=4e-7)
        np.testing.assert_allclose(np.quantile(boots,[.025,.975]),scores["paired"][k]["ci95"],atol=4e-7)
    for name,k in (("native","raw_mid"),("selected","selected_mid")):
        diff=arrays[k].astype(float)-arrays["true_mid"]
        np.testing.assert_allclose(np.sqrt(np.square(diff).mean(1)).mean(), scores["mid_rmse"][name],atol=4e-7)
    assert arrays["clock_mass"].shape==(7,1) and (arrays["clock_mass"]==1).all()
    residual_r2=1-np.square(arrays["selected"]-y).sum()/np.square(arrays["common"]-y).sum()
    np.testing.assert_allclose(residual_r2,scores["selected_residual_r2"],atol=4e-6)
    report=dict(test_donors=len(y),development_checks=len(results),test_scores=len(errors),
                measured_endpoint_recomputed=True,winner=scores["winner"],rmse={k:float(v.mean()) for k,v in errors.items()},
                source_sha256=sha256(args.archive.read_bytes()).hexdigest(),
                prediction_sha256=sha256((args.run/"arrays.npz").read_bytes()).hexdigest())
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Verified",report["test_scores"],"scores on",len(y),"test donors")


if __name__=="__main__":
    main()
