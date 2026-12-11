"""Replay historical checkpoints and exercise the single-encoder training path."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from src.world import training
from src.world.config import WorldConfig
from src.world.data import Archive
from src.world.trajectory import fit_transition, load_stepper


def main():
    archive = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI")
    sys.path.append(str(archive))
    from train import predictions

    device = "cuda"
    observed = {}
    max_error = 0.0
    for study in ("cuomo", "jerber"):
        n = 0
        for fold in range(5):
            dataset = Archive(archive / "data" / f"{study}-{fold}.npz", "endpoint")
            for seed in (71, 103, 137):
                for arm in ("ema", "reconstruct"):
                    path = archive / "weights" / f"{study}-{fold}-{seed}-{arm}.pt"
                    model, checkpoint, stats = load_stepper(path, device)
                    assert any(k.startswith("teacher.") for k in checkpoint["world_state"])
                    assert not hasattr(model.world, "teacher")
                    reloaded = predictions(dataset, model, stats, device)
                    with np.load(path.with_suffix(".npz")) as original:
                        for key in ("open", "origin", "restart"):
                            max_error = max(max_error, float(np.max(abs(reloaded[key]-original[key]))))
                            np.testing.assert_allclose(reloaded[key], original[key], atol=2e-5, rtol=1e-5)
                    n += 1
        observed[study] = n
    cfg = training.TrainConfig(steps=16, batch=8, cap=24, eval_every=8, seed=71,
                               device=device, spatial_mode="off", structure_weight=0.)
    parent = Path("tabula-teacherless.pt")
    log = training.pretrain(archive/"data/static.npz", parent, cfg, world_config=WorldConfig.small(128))
    checkpoint = training.read(parent)
    assert not any(k.startswith(("teacher.", "mask_predictor.")) for k in checkpoint["world_state"])
    summary = {}
    for study in ("cuomo", "jerber"):
        path = archive/"data"/f"{study}-0.npz"
        dest = Path(f"{study}-teacherless.pt")
        fit_transition(path, parent, dest, cfg, horizon=2)
        model, _, stats = load_stepper(dest, device)
        out = predictions(Archive(path, "endpoint"), model, stats, device)["open"]
        assert np.isfinite(out).all()
        summary[study] = list(out.shape)
    result = dict(old_checkpoints=observed, original_prediction_fields=["open","origin","restart"],
                  max_original_prediction_difference=max_error,
                  new_training_updates_per_stage=cfg.steps, new_pretraining_last_validation=log[-1],
                  new_test_trajectory_shapes=summary, new_parent_sha256=training.file_hash(parent))
    Path("ema-gate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
