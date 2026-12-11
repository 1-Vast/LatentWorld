"""Run the fixed upstream natural-transition baseline with the R3 representation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare import digest, save
from src.tasks.rna_trajectory_evaluation import evaluate_rollout
from src.world.data import Archive, GeneStats
from src.world.training import FORMAT, TrainConfig, calibrate, load_world, save as checkpoint
from src.world.trajectory import fit_transition


def fit(a, frozen):
    archive = Archive(a.source, "endpoint")
    assert digest(a.source) == frozen["checksums"]["edges.npz"]
    raw = torch.load(a.representation, map_location="cpu", weights_only=False)
    selection = json.loads((a.representation.parent/"static_selection.json").read_text())
    assert selection["genes_sha256"] == frozen["genes_sha256"]
    stats = GeneStats(np.zeros(archive.genes), np.ones(archive.genes), np.ones(archive.genes, dtype=int))
    config = TrainConfig(steps=a.steps, batch=8, cap=64, seed=a.seed, eval_every=100, device=a.device)
    payload = dict(format=FORMAT, stage="representation", world_config=raw["config"],
                   gene_groups=raw["state"]["encoder.gene_groups"].tolist(), program_matrix=None,
                   world_state=raw["state"], stats=stats.state(), schema=archive.schema(),
                   physical_identity_registry={}, train_groups=[], val_groups=[], used_populations=[],
                   representation_sha256=digest(a.representation), static_selection_sha256=raw["selection_sha256"],
                   audit_note="Latent calibration on temporal fit only. Representation pretraining used CP10K log1p "
                              "directly, so the input scaler is identity. Cross-study anonymous identity is unknown.")
    world = load_world(payload, a.device)
    calibrate(world, archive, stats, config, torch.device(a.device))
    payload["world_state"] = world.state_dict()
    parent = a.out/"parent.pt"
    checkpoint(parent, payload)
    native = a.out/"transition.pt"
    log = fit_transition(a.source, parent, native, config, horizon=2, path_batching="cache")
    save(a.out/"training.json", dict(seed=a.seed, steps=a.steps, history=log, checkpoint_sha256=digest(native),
                                   parent_sha256=digest(parent), split_sha256=digest(a.manifest)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "development", "historical"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--representation", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=7, choices=(7,17,29))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(3)
    a.out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(a.manifest.read_text())
    assert frozen["frozen"]
    if a.mode == "fit":
        fit(a, frozen)
    else:
        assert digest(a.source) == frozen["checksums"]["edges.npz"]
        assert json.loads((a.out/"training.json").read_text())["checkpoint_sha256"] == digest(a.out/"transition.pt")
        report = evaluate_rollout(a.out/"transition.pt", a.source, a.device, seed=a.seed, cap=64,
                                  split="val" if a.mode=="development" else "test")
        save(a.out/(a.mode+".json"), report)
