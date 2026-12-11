"""Validate the released branch shrinkage score on actual sibling clone endpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import sparse
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = HERE.parents[1] / "2026-12-03-report10/history/raw/wm989"
sys.path.insert(0, str(ROOT))
from src.drug import ActionConfig, ConditionedExperiment
from src.world import WorldConfig, LatentWorld
from src.world.data import Archive, GeneStats
from src.world.training import FORMAT, endpoint_partitions, file_hash, save
from src.world.trajectory import advance


def prepare(work):
    # These measured libraries share an initial treatment and a 28-day follow-up.
    libraries = ("cis", "cistococl2", "cistodabtram")
    counts = sparse.load_npz(RAW / "wm989_counts.npz").tocsr()
    genes = np.array((RAW / "wm989_genes.txt").read_text().splitlines())
    with (RAW / "wm989_groups.tsv").open() as stream:
        groups = list(csv.DictReader(stream, delimiter="\t"))
    assert counts.shape == (len(groups), len(genes))
    mapping = [{r["clone"]: i for i,r in enumerate(groups) if r["library"]==library and int(r["n"])>=2}
               for library in libraries]
    clones = sorted(set.intersection(*(set(d) for d in mapping)),
                    key=lambda c: hashlib.sha256(c.encode()).digest())
    assert len(clones)==18
    split = np.repeat(["train","val","test"], [10,4,4])
    counts = (sparse.diags(10000 / np.asarray(counts.sum(1)).ravel()) @ counts).tocsr()
    counts.data = np.log1p(counts.data)
    x = [counts[[table[c] for c in clones]] for table in mapping]
    cols = np.argsort(-np.asarray(x[0][:10].mean(0)).ravel(), kind="stable")[:64]
    values = np.stack([m[:,cols].toarray() for m in x], axis=1).astype(np.float32)
    ids = np.array(clones)
    n = 2*len(ids)
    treatments = np.tile(libraries[1:],len(ids))
    target = np.char.add(np.char.add(treatments, "/"), np.repeat(ids,2))
    np.savez_compressed(work/"edges.npz", feature_names=genes[cols], expression_unit="log1p_normalized",
        normalization_target_sum=10000., observation_unit="population_mean", species="human",
        source_x=np.repeat(values[:,:1],2,axis=0),target_x=values[:,1:].reshape(n,1,64),
        source_valid=np.ones((n,1),bool),target_valid=np.ones((n,1),bool),
        source_observed=np.ones((n,64),bool),target_observed=np.ones((n,64),bool),
        group_id=np.repeat(ids,2),split=np.repeat(split,2),source_id=np.repeat(np.char.add("cis/",ids),2),
        target_id=target,trajectory_id=target,step_index=np.zeros(n,int),event=np.ones(n,int),
        elapsed_hours=np.full(n,28*24,dtype=np.float32),source_kind="pretreatment",endpoint_label="round2_28d",
        protocol="group", condition_id=treatments, family_id=treatments, background_id=np.full(n,"WM989_after_round1_cis"),
        action_version="wm989_protocol_onehot",dose_unit="relative",active=np.ones(n,bool),intensity=np.ones(n,"f"),
        action_protocol_x=np.tile(np.eye(2,dtype="f"),(len(ids),1)),action_protocol_mask=np.ones((n,2),bool),
        action_protocol_names=np.array(libraries[1:]))


def fit_fixture(work):
    # Actual RNA supervision, fixed update count; no attempt to infer a missing pre-round-one RNA.
    arc = Archive(work/"edges.npz","endpoint")
    stats=GeneStats.fit(arc)
    torch.manual_seed(54)
    wc=WorldConfig.small(64,width=16,latent=8,groups=4,heads=2,action_dim=8)
    ac=ActionConfig(arc.action_blocks,dim=8,heads=2,depth=1)
    model=ConditionedExperiment(LatentWorld(wc),ac,"pretreatment")
    model.eval()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    b=arc.batch(arc.indices("train"),stats,"cpu")
    losses=[]
    for _ in range(20):
        opt.zero_grad()
        state=advance(model,model.world.initial_state(b["source"]),b,arc.source_kind)
        loss=(model.world.decode(state["z"])-b["target"]["x"]).square().mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    payload=dict(format=FORMAT,stage="endpoint",world_config=wc.to_dict(),action_config=ac.to_dict(),
        world_state=model.world.state_dict(),action_state=model.action_encoder.state_dict(),
        gene_groups=model.world.encoder.gene_groups.tolist(),schema=arc.schema(),stats=stats.state(),
        archive_hash=file_hash(work/"edges.npz"),protocol=arc.protocol,partition_protocols=[arc.protocol],
        endpoint_partitions=endpoint_partitions(arc),train_groups=sorted(set(arc.groups[arc.indices("train")])),
        val_groups=[], used_populations=sorted(set(arc.sources[arc.indices("train")])|set(arc.target_ids[arc.indices("train")])) )
    save(work/"checkpoint.pt",payload)
    (work/"train.json").write_text(json.dumps(losses))


def evaluate(work):
    output=work/"evaluation.json"
    cmd=[sys.executable,"-B",str(ROOT/"main.py"),"evaluate-rollout","--checkpoint",str(work/"checkpoint.pt"),
         "--data",str(work/"edges.npz"),"--out",str(output),"--split","test","--device","cpu"]
    subprocess.run(cmd,check=True,capture_output=True)
    res=json.loads(output.read_text())
    branch=res["horizons"]["1"]["branches"]
    pack=Archive(work/"edges.npz","endpoint")
    # Reconstruct each population from the authors' RNA counts, independently of the saved float32 archive.
    raw = sparse.load_npz(RAW/"wm989_counts.npz").tocsr()
    with (RAW/"wm989_groups.tsv").open() as stream:
        names = {(r["library"],r["clone"]):i for i,r in enumerate(csv.DictReader(stream,delimiter="\t"))}
    gene_index = {g:i for i,g in enumerate((RAW/"wm989_genes.txt").read_text().splitlines())}
    features = [gene_index[g] for g in pack.features]
    def observed(lib):
        indices = [names[lib,c] for c in pack.groups[::2]]
        subset = raw[indices].astype(float)
        depth = np.asarray(subset.sum(1))
        return np.log1p(10000*subset[:,features].toarray()/depth).astype(np.float32)
    start = observed("cis")
    np.testing.assert_array_equal(start,pack.data["source_x"][::2,0])
    scale=start[:10].astype(float).std(0)
    scale[scale<1e-5]=1
    delta=(observed("cistococl2").astype(float)-observed("cistodabtram").astype(float))/scale.astype(np.float32)
    common=delta[:10].mean(0)
    def error(part, factor):
        return np.sqrt(np.square(delta[part]-factor*common).mean(1)).mean()
    grid=np.linspace(0,1,11)
    dev=[error(slice(10,14),a) for a in grid]
    alpha=float(grid[np.argmin(dev)])
    test=float(error(slice(14,18),alpha))
    official=branch["controls"]["shrunk_common"]
    calibration=branch["common_shrinkage"]
    assert calibration["source"]=="val" and np.isclose(calibration["coefficient"],alpha)
    assert calibration["calibration_pairs"]==calibration["calibration_groups"]==4
    assert official["pairs"]==official["groups"]==4 and abs(test-official["method_rmse"])<1e-6
    assert abs(error(slice(14,18),0)-branch["zero"])<1e-6
    status=dict(source="GSE253739", unit="retrospective clones within one study and cell line",
        source_count_sha256=file_hash(RAW/"wm989_counts.npz"), measurements="three pseudobulks, each >=2 cells per clone",
        comparison=["cistococl2","cistodabtram"],gene_panel=pack.features.tolist(),clone_counts=[10,4,4],
        hours_after_observed_state=28*24,observed_untreated_start=False,relative_intensity="protocol present",
        weight_fit="native ConditionedExperiment fitted 20 updates on 10 training clones; no test or validation RNA in fitting",
        initial_final_train_mse=[json.loads((work/"train.json").read_text())[i] for i in (0,-1)],
        independent_grid=grid.tolist(),dev_rmse=dev,independently_selected_coefficient=alpha,
        independent_held_shrunk_common_rmse=test,held_unshrunk_common_rmse=float(error(slice(14,18),1)),
        held_zero_rmse=float(error(slice(14,18),0)),official_held_open_rmse=branch["open"],
        official_shrinkage=calibration,official_held_matched=official,abs_replay_diff=abs(test-official["method_rmse"]))
    (HERE/"branch_wm989.json").write_text(json.dumps(status,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in status.items() if "rmse" in k and k!="dev_rmse"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--phase",choices=("fit","score","all"),default="all")
    a=p.parse_args()
    torch.set_num_threads(1)
    a.work.mkdir(parents=True,exist_ok=True)
    if a.phase in ("fit","all"):
        prepare(a.work)
        fit_fixture(a.work)
    if a.phase in ("score","all"):
        evaluate(a.work)
