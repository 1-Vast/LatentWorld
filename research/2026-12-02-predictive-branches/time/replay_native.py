"""Replay the archived Cuomo and Jerber Transformer with the core StageClock."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.world.physical_time import StageClock


def rmse(prediction, truth, groups):
    per_population = np.sqrt(np.mean((prediction - truth)**2, axis=-1))
    return float(np.mean([per_population[groups == group].mean() for group in np.unique(groups)]))


@torch.no_grad()
def evaluate(name, panel, architecture, build):
    schedule = np.r_[0., np.cumsum(panel[name + "_hours"].astype(float))]
    values, roles = panel[name + "_x"], panel[name + "_split"]
    train, held = values[roles == "train"], values[roles == "test"]
    groups = panel[name + "_group"][roles == "test"]
    features = tuple(str(i) for i in range(values.shape[-1]))
    clock = StageClock.fit(train, schedule, feature_names=features, condition_id=name)
    model = build(torch.from_numpy(train))
    model.load_state_dict(torch.load(architecture / f"{name}-native-19.pt", map_location="cpu", weights_only=True))
    model.eval()
    pairs = list(combinations(range(len(schedule)), 2))
    truth = held[:, [end for _, end in pairs]]
    counts, correct, outputs = [], [], {}
    for start, end in pairs:
        result = clock.rollout(torch.from_numpy(held[:, start]), [schedule[end] - schedule[start]],
                               feature_names=features, condition_id=name,
                               encode=model.start, step=model.step, decode=model.output)
        pred = result.expression[:, :, 0].numpy()
        mass = result.probability
        known, = np.flatnonzero(result.start_stages == start)
        selected = mass.argmax(axis=1)
        counts.append(len(result.start_stages))
        correct.extend(selected == known)
        forecasts = dict(
            known=pred[:, known], duration=pred.mean(axis=1),
            rna=np.einsum("nk,nkg->ng", mass, pred), hard=pred[np.arange(len(held)), selected],
            swapped=np.einsum("nk,nkg->ng", mass[:, ::-1], pred),
        )
        for method, forecast in forecasts.items():
            outputs.setdefault(method, []).append(forecast)

    predictions = {method: np.stack(values, axis=1) for method, values in outputs.items()}
    ambiguous = np.asarray(counts) > 1
    return dict(
        scores={method: rmse(pred, truth, groups) for method, pred in predictions.items()},
        ambiguous={method: rmse(pred[:, ambiguous], truth[:, ambiguous], groups)
                   for method, pred in predictions.items()} if ambiguous.any() else {},
        counts=counts, source_accuracy=float(np.mean(correct)),
        by_group={str(group): {method: rmse(pred[groups == group], truth[groups == group], groups[groups == group])
                              for method, pred in predictions.items()} for group in np.unique(groups)},
    )


def compare(actual, expected, path="native"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Keys differ at {path}")
        return max((compare(actual[key], expected[key], f"{path}.{key}") for key in expected), default=0.)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-7, err_msg=path)
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--architecture", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.architecture))
    from compare import Arm, Predictor

    with np.load(args.panels, allow_pickle=False) as panel:
        native = {name: evaluate(name, panel, args.architecture, lambda x: Predictor(Arm("native"), x))
                  for name in ("Cuomo", "Jerber")}
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["native"]
    difference = compare(native, reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(native=native, max_abs_difference=difference), indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps(dict(cohorts=len(native), max_abs_difference=difference)))


if __name__ == "__main__":
    main()
