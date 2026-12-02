"""Change only the coupling mask in the selected developmental ODE."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from field import SEEDS, Settings, digest, dump, fingerprints, fit_model, loaded_panels, measures, predict


def verify(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    archive = path.parent / "coupling_predictions.npz"
    assert digest(archive) == receipt["prediction_sha256"]
    with np.load(archive, allow_pickle=False) as data:
        for dataset, record in receipt["datasets"].items():
            actual, groups = data[f"{dataset}_actual"], data[f"{dataset}_group"]
            for arm, scored in record["scores"].items():
                observed = measures(data[f"{dataset}_{arm}"], actual, groups)
                np.testing.assert_allclose(observed["by_step"], scored["by_step"], atol=1e-12, rtol=0)
                assert observed["by_group"].keys() == scored["by_group"].keys()
                for label in observed["by_group"]:
                    np.testing.assert_allclose(observed["by_group"][label], scored["by_group"][label],
                                               atol=1e-12, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cuomo", "jerber", "out", "verify"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified {args.verify}", flush=True)
        return
    if not all((args.cuomo, args.jerber, args.out)):
        parser.error("supply --cuomo, --jerber and the --out directory of the primary run")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    development_path, score_path = (args.out / name for name in ("development.json", "scores.json"))
    development = json.loads(development_path.read_text(encoding="utf-8"))
    primary = json.loads(score_path.read_text(encoding="utf-8"))
    main_archive = args.out / "predictions.npz"
    assert development["fingerprints"] == primary["fingerprints"] == fingerprints(args)
    assert digest(main_archive) == primary["prediction_sha256"]
    assert digest(development_path) == primary["development_sha256"]
    assert primary["selected"] == development["selected"] and development["seeds"] == list(SEEDS)
    selected = primary["selected"]
    settings = Settings(**development["candidates"][selected]["settings"])
    results, arrays = {}, {}
    with np.load(main_archive, allow_pickle=False) as saved:
        for name, panel in loaded_panels(args).items():
            history, units, _, _, fit, dev, test = panel
            train, initial = history[fit | dev], history[test, 0]
            truth, group = history[test, 1:], units[test]
            np.testing.assert_array_equal(truth, saved[f"{name}_actual"])
            np.testing.assert_array_equal(initial, saved[f"{name}_initial"])
            predictions, training = {}, {}
            for arm in ("joint", "independent"):
                if arm == settings.coupling:
                    predictions[arm] = saved[f"{name}_{selected}"]
                    continue
                model_settings = replace(settings, coupling=arm)
                fitted = [fit_model(train, name, model_settings, seed, development["epochs"], device)
                          for seed in SEEDS]
                predictions[arm] = predict([model for model, _ in fitted], initial, truth.shape[1])
                training[arm] = [receipt for _, receipt in fitted]
            results[name] = {"scores": {label: measures(value, truth, group) for label, value in predictions.items()},
                             "training": training}
            arrays.update({f"{name}_{label}": array for label, array in
                           dict(actual=truth, group=group, test_rows=np.flatnonzero(test), **predictions).items()})
    archive = args.out / "coupling_predictions.npz"
    np.savez_compressed(archive, **arrays)
    receipt = args.out / "coupling_scores.json"
    dump(receipt, {"selected": selected, "selected_coupling": settings.coupling,
                   "primary_sha256": digest(score_path), "development_sha256": digest(development_path),
                   "code_sha256": digest(Path(__file__)), "prediction_sha256": digest(archive),
                   "datasets": results})
    verify(receipt)
    print(json.dumps({name: {arm: rows["by_step"] for arm, rows in dataset["scores"].items()}
                      for name, dataset in results.items()}), flush=True)


if __name__ == "__main__":
    main()
