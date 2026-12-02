"""Run the public CLI and check source-only forecasts against every measured endpoint."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
ART=HERE/"artifacts"
SOURCE=HERE/"inputs"
sys.path.insert(0,str(PROJECT))


def main():
    ART.mkdir(exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUTF8="1")
    def cli(*args):
        proc=subprocess.run([sys.executable,"-B",str(PROJECT/"main.py"),*map(str,args)],env=env,capture_output=True,text=True,encoding="utf8")
        if proc.returncode:
            raise RuntimeError(proc.stdout+proc.stderr)
        print("finished",args[0],flush=True)
    train=["--seed","23","--batch","8","--cap","16","--eval-every","20","--lr","0.001"]
    cli("pretrain","--data",SOURCE/"static.npz","--out",ART/"representation.pt","--preset","small",
        "--config",HERE/"config.json","--steps","100",*train)
    cli("fit-transition","--data",SOURCE/"edges.npz","--parent",ART/"representation.pt","--out",ART/"base.pt",
        "--horizon","2","--steps","120",*train)
    cli("evaluate-rollout","--data",SOURCE/"edges.npz","--checkpoint",ART/"base.pt","--out",ART/"evaluation.json","--cap","16","--seed","23")
    cli("rollout","--query",SOURCE/"query.npz","--checkpoint",ART/"base.pt","--out",ART/"source-only.npz","--seed","23")
    verify()


def verify():
    from src.world.data import Archive, GeneStats
    from src.world.training import load_world
    receipt=json.loads((HERE/"sources.json").read_text())
    for name,digest in receipt["fingerprints"].items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest
    e=np.load(SOURCE/"edges.npz",allow_pickle=False)
    query=np.load(SOURCE/"query.npz",allow_pickle=False)
    assert not any(k.startswith("target") for k in query)
    ref=np.load(SOURCE/"references.npz",allow_pickle=False)
    p=np.load(ART/"source-only.npz",allow_pickle=False)
    rows=e["split"]=="test"
    target=e["target_x"][rows].mean(1)
    predicted=p["expression_mean"]
    assert predicted.shape==target.shape and np.array_equal(query["step_index"],e["step_index"][rows])
    cp=torch.load(ART/"base.pt",map_location="cpu",weights_only=True)
    assert hashlib.sha256((ART/"representation.pt").read_bytes()).hexdigest()==cp["parent_hash"]
    rep=torch.load(ART/"representation.pt",map_location="cpu",weights_only=True)
    state_changed=[k for k,v in rep["world_state"].items() if not torch.equal(v,cp["world_state"][k])]
    assert state_changed and all(k.startswith(("transition.drift_","transition.protocol_")) for k in state_changed)
    frozen=load_world(rep,"cpu").eval()
    static=Archive(SOURCE/"static.npz","static")
    sts=GeneStats(**rep["stats"])
    cloud=static.batch(static.indices("test"),sts,"cpu")["source"]
    # Hide three of eight whole gene groups in each independently measured cell.
    shape=(*cloud["valid"].shape, frozen.config.groups)
    order=torch.rand(shape,generator=torch.Generator().manual_seed(23)).argsort(-1)
    hide=torch.zeros(shape,dtype=torch.bool).scatter_(-1,order[...,:3],True)
    selected=hide[...,frozen.encoder.gene_groups] & cloud["observed"]
    with torch.no_grad():
        latent,_=frozen.encoder(cloud["x"],cloud["observed"],hide)
        decoded=frozen.decoder(latent)
        mr=float(((decoded-cloud["x"])[selected].square().mean()).sqrt())
        null=float(cloud["x"][selected].square().mean().sqrt())
    stats=cp["stats"];std=np.array(stats["std"])
    err=np.sqrt(np.mean(((predicted-target)/std)**2,axis=1))
    # Post-hoc diagnostic: decompose the decoder's initial absolute error from
    # its forecast displacement while keeping both the checkpoint and target fixed.
    qa=Archive(SOURCE/"query.npz","query")
    q=qa.batch(np.arange(qa.n),sts,"cpu")["source"]
    with torch.no_grad():
        start_state=frozen.initial_state(q)
        decoded=sts.inverse(frozen.decode(start_state["z"]).mean(1)).numpy()
    observed=query["source_x"].mean(1)
    anchored=observed+predicted-decoded
    anchor_err=np.sqrt(np.mean(((anchored-target)/std)**2,axis=1))
    decode_err=np.sqrt(np.mean(((decoded-observed)/std)**2,axis=1))
    stored=json.loads((ART/"evaluation.json").read_text())
    discrepancy=max(abs(s["open"]-err[i]) for i,s in
                    ((np.flatnonzero((query["trajectory_id"]==s["trajectory"]) & (query["step_index"]==s["horizon"]-1)).item(),s)
                     for s in stored["rows"]))
    assert discrepancy<1e-5
    def rmse(other,step):
        q=query["step_index"]==step
        return float(np.mean(np.sqrt(np.mean((predicted[q]-other[q])**2,axis=1))))
    out=dict(checkpoint_sha256=hashlib.sha256((ART/"base.pt").read_bytes()).hexdigest(),steps=len(predicted),
             static_blind_cells=int(cloud["valid"].sum()),static_masked_rna_rmse=mr,static_training_mean_rmse=null,
             trained_model_parameters=state_changed,
             posthoc_origin_decoder_rmse=float(decode_err[query["step_index"]==0].mean()),
             posthoc_origin_anchored_rmse=[float(anchor_err[query["step_index"]==h].mean()) for h in range(2)],
             max_normalized_cli_metric_error=float(discrepancy),test_history_count=len(np.unique(query["trajectory_id"])),
             test_full_group_counts=ref["test_cell_counts"].tolist(),
             original_log_expression_rmse=dict(ten_observed_cells=[rmse(target,h) for h in range(2)],
                                               all_measured_cells=[rmse(ref["all_cell_means"],h) for h in range(2)]))
    (ART/"verification.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["--verify-only"]:
        verify()
    else:
        main()
