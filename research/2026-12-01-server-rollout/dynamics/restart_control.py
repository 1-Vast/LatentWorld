"""Compare true stage-2 restart with same-group restart matched on initial RNA."""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from run import (fit_net, grouped_scores, linear_step, network_step, split_panel,
                 sqdistance, verify)


def matched_swap(initial, groups):
    mapping = np.empty(len(initial), dtype=int)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        costs = sqdistance(initial[rows], initial[rows])
        keys = tuple(range(len(rows)))
        choices = (swap for swap in permutations(keys) if all(i != j for i, j in zip(keys, swap)))
        mapping[rows] = rows[list(min(choices, key=lambda swap: costs[list(keys), list(swap)].sum()))]
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuomo", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    verify(args.receipt)
    saved = json.loads(args.receipt.read_text(encoding="utf-8"))
    assert saved["dataset"] == "Cuomo"
    assert saved["code_sha256"] == {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                    for name in ("run.py", "successor.py")}
    assert saved["input_sha256"] == sha256(args.cuomo.read_bytes()).hexdigest()
    model_name = saved["diagnostic_model"]
    settings = saved["selected"][model_name]["parameters"]
    history, unit, _, _, fit, development, testing = split_panel(args.cuomo, "Cuomo")
    train, actual = history[fit | development], history[testing]
    rows, groups = np.flatnonzero(testing), unit[testing]
    assert saved["test_rows"] == rows.tolist()
    base, step = linear_step(train, settings["ridge"], settings["shrink"])
    if "residual_scale" in settings:
        torch.set_num_threads(1)
        device = torch.device(args.device)
        models = [fit_net(train, base, seed, model_name.startswith("multistep"), model_name.endswith("direction"),
                          device, saved["epochs"])[0] for seed in saved["seeds"]]
        step = network_step(models, device, settings["residual_scale"])

    swapped = matched_swap(actual[:, 0], groups)
    assert np.all(swapped != np.arange(len(actual))) and np.array_equal(groups, groups[swapped])
    assert np.array_equal(np.sort(swapped), np.arange(len(actual)))
    own = step(actual[:, 2], 2)
    matched = step(actual[swapped, 2], 2)
    with np.load(args.receipt.parent / saved["prediction_file"], allow_pickle=False) as archive:
        old_own = archive["observed_restart"][:, 2]
        np.testing.assert_allclose(own, old_own, atol=1e-4, rtol=1e-4)
        cyclic = archive[model_name][:, 2]

    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {"open_loop": cyclic, "own_measured_restart": own, "matched_measured_restart": matched}
    data_file = args.out / "cuomo_matched_restart.npz"
    np.savez_compressed(data_file, rows=rows, groups=groups, swapped_rows=rows[swapped],
                        measured=actual[:, 3], matched_initial_rmse=np.sqrt(
                            np.square(actual[:, 0] - actual[swapped, 0]).mean(1)), **outputs)
    scores = {name: {group: metrics[0] for group, metrics in
                     grouped_scores(prediction[:, None], actual[:, None, 3], groups).items()}
              for name, prediction in outputs.items()}
    result = {
        "model": model_name, "device": args.device,
        "base_receipt_sha256": sha256(args.receipt.read_bytes()).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "prediction_sha256": sha256(data_file.read_bytes()).hexdigest(),
        "max_diff_from_saved_restart": float(np.max(np.abs(own - old_own))),
        "scores": scores, "macro_rmse": {name: float(np.mean(list(grouped.values())))
                                         for name, grouped in scores.items()},
    }
    with np.load(data_file, allow_pickle=False) as archive:
        for name in outputs:
            replay = grouped_scores(archive[name][:, None], archive["measured"][:, None], archive["groups"])
            assert {group: values[0] for group, values in replay.items()} == result["scores"][name]
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.out / "cuomo_matched_restart.json").write_text(payload, encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
