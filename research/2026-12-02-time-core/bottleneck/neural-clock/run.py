"""Fit fixed-budget calendar ablation using the public world-model CLI."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
PROD=ROOT/"research/2026-12-02-core-integration/production"
PARENT=PROD/"artifacts/representation.pt"


def files(path,**extra):
    with np.load(path,allow_pickle=False) as z:
        return {**dict(z),**extra}


def main(train,cross_runtime=False):
    env={**os.environ,**{k:"1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}
    def cli(*args):
        subprocess.run([sys.executable,"-B",str(ROOT/"main.py"),*map(str,args)],check=True,env=env)
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    def load(f):
        return torch.load(f,map_location="cpu",weights_only=True)
    def write(name,o):
        (HERE/name).write_text(json.dumps(o,indent=2,allow_nan=False)+"\n",encoding="utf8")
    res={"parent_sha256":digest(PARENT),"torch":str(torch.__version__),"device":"cpu","arms":{}}
    predictions={}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        edges=PROD/"inputs/edges.npz"; query=PROD/"inputs/query.npz"
        raw=files(edges); start=raw["step_index"]==0
        assert np.all(raw["elapsed_hours"][start]==456) and np.all(raw["elapsed_hours"][~start]==528)
        q=files(query)
        known=work/"known-edges.npz"; origin=work/"origin-query.npz"
        np.savez_compressed(known,**files(edges,source_time_hours=np.where(start,264.,720.)))
        np.savez_compressed(origin,**files(query,source_time_hours=np.where(q["step_index"]==0,264.,np.nan)))
        reference=load(PROD/"artifacts/base.pt")
        parent=load(PARENT)
        for name,data,source in (("relative",edges,query),("known",known,origin)):
            checkpoint=HERE/(name+".pt")
            if train:
                cli("fit-transition","--data",data,"--parent",PARENT,"--out",checkpoint,"--horizon",2,
                    "--steps",120,"--seed",23,"--batch",8,"--cap",16,"--eval-every",20,"--lr",.001,"--device","cpu")
            fitted=load(checkpoint)
            assert fitted["archive_hash"]==digest(data)
            summary=work/(name+".json")
            cli("evaluate-rollout","--data",data,"--checkpoint",checkpoint,"--out",summary,"--cap",16,"--seed",23)
            predpath=work/(name+".npz")
            cli("rollout","--query",source,"--checkpoint",checkpoint,"--out",predpath,"--seed",23)
            pred=files(predpath); r=json.loads(summary.read_text(encoding="utf8"))
            if name=="known":
                np.testing.assert_array_equal(pred["predicted_time_hours"],np.where(q["step_index"]==0,720.,1248.))
            else:
                assert "predicted_time_hours" not in pred
            ii=np.flatnonzero(raw["split"]=="test")
            np.testing.assert_array_equal(pred["trajectory_id"],raw["trajectory_id"][ii])
            np.testing.assert_array_equal(pred["step_index"],raw["step_index"][ii])
            truth=raw["target_x"][ii].mean(1)
            err=np.sqrt((((pred["expression_mean"]-truth)/np.asarray(fitted["stats"]["std"]))**2).mean(1))
            for row in r["rows"]:
                chosen=(pred["trajectory_id"]==row["trajectory"])&(pred["step_index"]==row["horizon"]-1)
                assert chosen.sum()==1 and abs(float(err[chosen][0])-row["open"])<1e-5
            assert all(torch.equal(fitted["world_state"][key],v) for key,v in parent["world_state"].items()
                       if not key.startswith("transition."))
            clock=fitted["world_state"]["transition.drift_source_clock"]
            if name=="relative":
                assert not torch.count_nonzero(clock)
                original=reference["world_state"]
                equal=all(torch.equal(fitted["world_state"][k],v) for k,v in original.items())
                changed={k:float((fitted["world_state"][k]-v).abs().max()) for k,v in original.items()
                         if not torch.equal(fitted["world_state"][k],v)}
                assert all(k.startswith(("transition.drift_","transition.protocol_weights")) for k in changed)
                res["relative_original_comparison"]={"bit_equal":equal,"changed_trainable_max_abs":changed}
                if not cross_runtime:
                    assert equal
            else:
                assert clock.norm()>0
            per={}
            for group in np.unique(raw["group_id"][ii]):
                select=raw["group_id"][ii]==group
                per[str(group)]=[float(err[select&(pred["step_index"]==h)].mean()) for h in (0,1)]
            res["arms"][name]=dict(checkpoint_sha256=digest(checkpoint),clock_norm=float(clock.norm()),
                                   history=fitted["history"],score_by_group=per,
                                   macro=np.array(list(per.values())).mean(0).tolist(),horizons=r["horizons"])
            predictions[name]=pred["expression_mean"]
        predictions.update(truth=truth,origin=q["source_x"].mean(1),trajectory=q["trajectory_id"],
                           group=raw["group_id"][ii],step=q["step_index"],gene_names=raw["feature_names"])
        np.savez_compressed(HERE/"predictions.npz",**predictions)
    write("scores.json",res)
    print({k:v["macro"] for k,v in res["arms"].items()})


if __name__=="__main__":
    main("--verify-only" not in sys.argv,"--cross-runtime" in sys.argv)
