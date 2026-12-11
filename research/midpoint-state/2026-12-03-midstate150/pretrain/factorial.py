"""Fill the two missing short-budget ablations and reuse the frozen action head."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from native import dump, learn, load_data, natural, restore


def phase_error(data, checkpoint):
    model, head, _ = restore(checkpoint)
    model.eval()
    result = {}
    with torch.inference_mode():
        for day in (2, 3, 7):
            ix = np.flatnonzero((data["sample"] == "32606") & (data["day_cpu"] == day))
            progress = []
            for x in data["x"][ix, None].split(256):
                z, _ = model.encoder(x, torch.ones_like(x, dtype=torch.bool))
                progress.extend(head(z).sigmoid().flatten().cpu().tolist())
            day_hat = 2 + 5 * np.array(progress)
            result[day] = {
                "n_cells": len(ix),
                "inferred_mean_day": float(np.mean(day_hat)),
                "cell_mean_absolute_error_in_days": float(np.mean(abs(day_hat - day))),
            }
    return result


def panel_response(panel, checkpoint, output):
    from drug import fit
    from paper_panel import score
    predictions, controls, endpoints = [], [], []
    for held in panel.lines:
        predicted, _, _ = fit(panel, held, checkpoint, checkpoint.stem, output, 140)
        baseline = panel.expression[panel.fold(held)[1]].mean(axis=0, dtype=np.float64)
        for cell, drug in panel.labels[panel.labels[:, 0] == held]:
            predictions.append(predicted[panel.drugs.index(drug)])
            controls.append(baseline)
            target = panel.expression[(panel.cell == cell) & (panel.action == drug)]
            endpoints.append(target.mean(axis=0, dtype=np.float64))
    predictions, endpoints, controls = map(np.stack, (predictions, endpoints, controls))
    np.savez_compressed(output / (checkpoint.stem + ".npz"), labels=panel.labels, pred=predictions)
    return score(predictions, endpoints, controls, np.arange(endpoints.shape[1]), panel.labels)


def main(args):
    sys.path.insert(0, str(args.benchmark))
    from paper_panel import PaperPanel
    from kaggle import KagglePanel

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(exist_ok=True, parents=True)
    data = load_data(args.data)
    arms = {"atac_only": (True, False), "phase_only": (False, True)}
    learn(args, data, args.out, arms)
    natural(args.out, data, arms)
    panels = {
        "sciplex": PaperPanel(),
        "kaggle": KagglePanel(args.kaggle_data, args.data / "schema.npz", args.kaggle_verified),
    }
    results = {"phase_by_true_day": {}, "drug": {}}
    # The clock loss is present only for these two models. All four models already have a matched
    # source-RNA comparison through the short-budget natural-history and drug evaluations.
    for name, file in (("phase_only", args.out / "phase_only.pt"), ("paired", args.first / "paired.pt")):
        results["phase_by_true_day"][name] = phase_error(data, file)
    # The original drug evaluation ran in a fresh process at PyTorch's default precision.
    torch.set_float32_matmul_precision("highest")
    for name in arms:
        for panel_name, panel in panels.items():
            output = args.out / panel_name
            output.mkdir(exist_ok=True)
            results["drug"][name + "/" + panel_name] = panel_response(panel, args.out / (name + "-natural.pt"), output)
    dump(args.out / "ablation.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("first", "out", "data", "benchmark", "kaggle-data", "kaggle-verified"):
        p.add_argument("--" + k, required=True, type=Path)
    p.set_defaults(batch=192, max_steps=9000, minimum=10**9, eval_every=300,
                   seconds=float("inf"), learning_rate=.0007, order_seed=371, resume_representation=None)
    main(p.parse_args())
