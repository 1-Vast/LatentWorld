"""Load measured contrasts and replay the frozen Stage 2A fold 0 transfer model."""

from collections import defaultdict
import importlib.util
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch


def _stage_model(stage, genes, fingerprint_size):
    spec = importlib.util.spec_from_file_location("stage2a_run", stage / "run.py")
    original = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(stage.resolve()))
    try:
        spec.loader.exec_module(original)
    finally:
        sys.path.pop(0)
    model = original.Transition(len(genes), 3 * fingerprint_size + 3)
    path = stage / "fold0-transfer.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return original, model.eval()


def _sciplex_archive(stage):
    keys = ("genes", "chemicals", "fp", "labels", "drug", "source", "target",
            "count", "reference_cells")
    with np.load(stage / "panel.npz", allow_pickle=False) as panel:
        return tuple(panel[key] for key in keys)


def _replicate_pairs(groups):
    for key, by_replicate in sorted(groups.items()):
        if set(by_replicate) == {"rep1", "rep2"}:
            for rep, indices in sorted(by_replicate.items()):
                yield key, rep, indices


def development(stage):
    """Use plate-matched active minus vehicle endpoints from unseen parent drugs."""
    stage = Path(stage)
    (genes, chemicals, fingerprints, labels, drugs, source, target,
     cells, reference_cells) = _sciplex_archive(stage)

    # Fold 0 and its neighboring validation fold were both excluded from the frozen fit.
    chemical_index = {key: i for i, key in enumerate(chemicals)}
    groups = defaultdict(lambda: defaultdict(list))
    for i, (label, drug) in enumerate(zip(labels, drugs, strict=True)):
        if chemical_index[drug] % 5 in (0, 1):
            line, rep, _, hours, _, dose, _ = label
            groups[drug, line, float(dose), float(hours)][rep].append(i)

    rows = list(_replicate_pairs(groups))
    keys, replicates, indices = zip(*rows, strict=True)
    drugs, _, doses, times = zip(*keys, strict=True)
    contexts = np.array(["/".join(map(str, key)) for key in keys])
    stage_run, model = _stage_model(stage, genes, fingerprints.shape[1])
    base = stage_run.z(np.stack([
        np.average(source[ix], axis=0, weights=reference_cells[ix]) for ix in indices
    ]))
    end = stage_run.z(np.stack([
        np.average(target[ix], axis=0, weights=cells[ix]) for ix in indices
    ]))
    bits = fingerprints[[chemical_index[key] for key in drugs]]
    active = stage_run.actions(bits, doses, times)
    vehicle = stage_run.actions(np.zeros_like(bits), np.zeros(len(rows)), times)
    raw = stage_run.predict(model, base, active) - stage_run.predict(model, base, vehicle)
    return dict(truth=end - base, base=base, middle=base, raw=raw, direct=raw,
                group=np.array(drugs), context=contexts, rep=np.array(replicates), state=base,
                action=active - vehicle, first_action=np.zeros_like(active))


def two_active(stage, held_drugs):
    """Replay measured active pairs supported on the same plate in each replicate."""
    stage = Path(stage)
    (genes, chemicals, fingerprints, labels, drugs, source, target,
     cells, reference_cells) = _sciplex_archive(stage)
    chemical_index = {key: i for i, key in enumerate(chemicals)}
    held_drugs = set(held_drugs)
    if not held_drugs <= {k for k, i in chemical_index.items() if i % 5 in (0, 1)}:
        raise ValueError("Every challenge drug must have been excluded from Stage 2A fold 0 fitting")

    plates = defaultdict(lambda: defaultdict(list))
    for i, (label, drug) in enumerate(zip(labels, drugs, strict=True)):
        if drug in held_drugs:
            line, rep, plate, hours, _, dose, _ = label
            plates[line, rep, plate, float(dose), float(hours)][drug].append(i)

    groups = defaultdict(lambda: defaultdict(list))
    for (line, rep, _, dose, hours), by_drug in plates.items():
        for lower, upper in combinations(sorted(by_drug), 2):
            key = lower, upper, line, dose, hours
            groups[key][rep].append((by_drug[lower], by_drug[upper]))

    rows = list(_replicate_pairs(groups))
    if not rows:
        raise ValueError("No two-active challenges are paired in both replicate labels")
    keys, replicates, pairs = zip(*rows, strict=True)
    lower, upper, _, doses, times = zip(*keys, strict=True)
    bottom = [[i for lo, _ in pair for i in lo] for pair in pairs]
    top = [[i for _, hi in pair for i in hi] for pair in pairs]
    # Use each plate's common zero-dose source once, keeping cross-arm matching exact.
    refs = [[lo[0] for lo, _ in pair] for pair in pairs]

    stage_run, model = _stage_model(stage, genes, fingerprints.shape[1])
    base = stage_run.z(np.stack([
        np.average(source[ix], axis=0, weights=reference_cells[ix]) for ix in refs
    ]))
    stop = stage_run.actions(np.zeros((len(rows), fingerprints.shape[1])), np.zeros(len(rows)), times)
    reference = stage_run.predict(model, base, stop)
    measured = []
    predicted = []
    actions = []
    for compounds, well_indices in ((lower, bottom), (upper, top)):
        measured.append(stage_run.z(np.stack([
            np.average(target[ix], axis=0, weights=cells[ix]) for ix in well_indices
        ])))
        bits = fingerprints[[chemical_index[key] for key in compounds]]
        active = stage_run.actions(bits, doses, times)
        actions.append(active - stop)
        predicted.append(stage_run.predict(model, base, active))

    raw = predicted[1] - predicted[0]
    pair_labels = np.array([f"{hi}/{lo}" for lo, hi in zip(lower, upper, strict=True)])
    contexts = np.array(["/".join(map(str, key)) for key in keys])
    return dict(truth=measured[1] - measured[0], base=base, middle=base, raw=raw, direct=raw,
                group=pair_labels, context=contexts, rep=np.array(replicates), state=base,
                action=actions[1] - actions[0], first_action=np.zeros_like(actions[0]),
                raw_upper=predicted[1] - reference, raw_lower=predicted[0] - reference,
                action_upper=actions[1], action_lower=actions[0],
                positive_drug=np.array(upper), negative_drug=np.array(lower))


def external(stage):
    """Use the two archival A375 numbers, with sequential minus withdrawal orientation."""
    stage = Path(stage)
    with np.load(stage / "panel.npz", allow_pickle=False) as panel:
        genes, geo, bits = (panel[key] for key in ("genes", "geo", "geo_fp"))

    if geo.shape != (2, 4, len(genes)) or bits.shape[0] != 2:
        raise ValueError("Expected two A375 numbers and two archived drug fingerprints")
    stage_run, model = _stage_model(stage, genes, bits.shape[1])
    base, middle, withdrawal, sequential = stage_run.z(geo).transpose(1, 0, 2)
    first = stage_run.actions(np.repeat(bits[:1], 2, axis=0), [2000, 2000], [72, 72])
    second = stage_run.actions(np.repeat(bits[1:], 2, axis=0), [10000, 10000], [72, 72])
    stop = stage_run.actions(np.zeros_like(bits), [0, 0], [72, 72])
    predicted_middle = stage_run.z(stage_run.predict(model, base, first))
    swapped_middle = stage_run.z(base + (predicted_middle - base)[::-1])

    def contrast(x):
        return stage_run.predict(model, x, second) - stage_run.predict(model, x, stop)

    numbers = np.array([1, 2])
    return dict(truth=sequential - withdrawal, base=base, middle=middle,
                raw=contrast(predicted_middle), direct=contrast(base), group=numbers,
                raw_restart=contrast(middle), raw_swapped=contrast(swapped_middle),
                context=np.array(["A375", "A375"]), rep=numbers, state=predicted_middle,
                swapped_state=swapped_middle, action=second - stop, first_action=first - stop)
