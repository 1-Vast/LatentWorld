"""Fit the native Stage 1A on Tabula, preserving a pre-optimization control."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from src.world import training
from src.world.data import Archive, GeneStats, audit_transfer
from src.world.model import LatentWorld
from src.runtime import setup

ROOT = Path("/root/autodl-tmp/lcw_corpora_20261204")
SEED = 20261204


def main():
    static = Archive(ROOT/"pilot/static", "static")
    temporal = Archive(ROOT/"large/temporal/edges.npz", "endpoint")
    audit_transfer(static, temporal)
    assert np.array_equal(static.features, temporal.features) and static.genes == 2048
    cfg = training.TrainConfig(steps=192, batch=24, cap=32, eval_every=48,
                               seed=SEED, device="cuda", spatial_mode="off", structure_weight=0.)
    config = training.model_config(static, small=True)
    device = setup(SEED, "cuda")
    init = LatentWorld(config, static.gene_groups, static.data.get("program_matrix")).to(device)
    training.calibrate(init, static, GeneStats.fit(static), cfg, device)
    initial_state = training._cpu_state(init)
    history = training.pretrain(ROOT/"pilot/static", "tabula-parent.pt", cfg, world_config=config)
    trained = training.read("tabula-parent.pt")
    keys = [k for k in initial_state if k.startswith("encoder.") and initial_state[k].is_floating_point()]
    diff = max(float((initial_state[k]-trained["world_state"][k]).abs().max()) for k in keys)
    assert diff > 0
    record = dict(panel_sha256=hashlib.sha256("\n".join(map(str,static.features)).encode()).hexdigest(),
                  features=static.genes, bags={s:len(static.indices(s)) for s in ("train","val","test")},
                  parent_sha256=training.file_hash("tabula-parent.pt"), max_encoder_parameter_difference=diff,
                  validation=history, code_root=training.__file__)
    trained.update(world_state=initial_state, history=[], control="random initialized encoder calibrated on same training cells")
    training.save("random-parent.pt", trained)
    Path("native-pretrain.json").write_text(json.dumps(record,indent=2))
    print("trained parent", record["parent_sha256"], flush=True)


if __name__=="__main__":
    main()
