"""Prepare deterministic disjoint assay bags and evaluate complete held-out batches."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from e04_model import MaskedCellEncoder
from natural_gpu import Transition, training_step


def load_bags(metadata, counts, axis, rng):
    populations = defaultdict(list)
    with gzip.open(metadata, 'rt') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            key = int(row['Differentiation']), int(row['CellWeek'])
            populations[key].append(row['library.barcode'])
    picks = {}
    for key, names in populations.items():
        assert len(names) >= 64
        picks.update({name: (key, i) for i, name in enumerate(rng.choice(sorted(names), 64, replace=False))})
    bags = {key: np.empty((64, len(axis)), dtype=np.float32) for key in populations}
    with gzip.open(counts, 'rt') as f:
        header = f.readline().rstrip('\n').split('\t')[1:]
        counts_per_name = Counter(header)
        axes_per_name = Counter(axis)
        index = {name: i for i, name in enumerate(header)}
        mask = np.array([name != '' and counts_per_name[name] == axes_per_name[name] == 1 for name in axis])
        columns = [index[name] for name, available in zip(axis, mask) if available]
        for line in f:
            barcode, data = line.split('\t', 1)
            match = picks.pop(barcode, None)
            if match is None:
                continue
            key, slot = match
            values = np.fromstring(data, sep='\t', dtype=np.float32)
            assert len(values) == len(header) and values.sum() > 0 and values.min() >= 0
            bags[key][slot] = 0
            bags[key][slot, mask] = np.log1p(values[columns] * (10000 / values.sum()))
            if not picks:
                break
    assert not picks, len(picks)
    return bags, mask


def evaluate(root, stage, checkpoint, axis_path, probe_dir, reset=False, horizon=2, calibrate=False,
             external_design=None, variance_update=False, crossfit_reader=False):
    sys.path.insert(0, str(probe_dir))
    import probe

    device = 'cuda'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    fields = ('genes', 'width', 'latent', 'depth', 'mode')
    def make_encoder(seed):
        torch.manual_seed(seed)
        model = MaskedCellEncoder(**{key: saved['config'][key] for key in fields}).to(device).eval()
        with torch.no_grad():
            if reset:
                for name in ('mean', 'scale'):
                    getattr(model, name).copy_(saved['model'][name])
            else:
                model.load_state_dict(saved['model'])
        return model
    with axis_path.open() as f:
        axis = [row['symbol'] for row in csv.DictReader(f, delimiter='\t')]
    if external_design is None:
        metadata = root / f'GSE114412_Stage_{stage}.all.cell_metadata.tsv.gz'
        counts = root / f'GSE114412_Stage_{stage}.raw_indrops_counts.tsv.gz'
        bags, mask = load_bags(metadata, counts, axis, np.random.default_rng(20261208))
        batch_of = {batch: batch for batch, _ in bags}
        steps = 8 if stage == 5 else 6
        windows = [(batch, start) for batch in sorted(batch_of) for start in range(steps - horizon)]
        if set(bags) != {(batch, day) for batch in batch_of for day in range(steps)}:
            raise ValueError('Unexpected batches or timepoints in published metadata')
        schedule_index = [day for _, day in windows]
    else:
        bags, mask, batch_of, schedule_of = external_design
        windows = [(unit, 0) for unit in sorted(batch_of)]
        schedule_index = [schedule_of[unit] for unit, _ in windows]
    batches = sorted(set(batch_of.values()))
    visible = torch.as_tensor(mask, device=device)
    encoded_by_seed = {}
    for seed in ((7, 17, 29) if reset else (7,)):
        encoder = make_encoder(seed)
        with torch.no_grad():
            encoded_by_seed[seed] = {
                key: encoder.encode(torch.from_numpy(x[:32]).to(device), visible).mean(0).cpu().numpy()
                for key, x in bags.items()}
            if variance_update:
                replicate = {key: encoder.encode(torch.from_numpy(x[32:]).to(device), visible)
                             .mean(0).cpu().numpy() for key, x in bags.items()}
    labels = [np.stack([bags[batch, day + leg].mean(0) for batch, day in windows])
              for leg in range(1, horizon + 1)]
    references = [np.stack([bags[batch, day + leg][32:].mean(0) for batch, day in windows])
                  for leg in range(horizon)]
    initial = np.stack([bags[batch, day][:32].mean(0) for batch, day in windows])
    schedule = np.eye(max(schedule_index) + 1)[schedule_index]
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    context = [t(np.c_[schedule, np.full(len(windows), leg)]) for leg in range(horizon)]
    result = []
    if calibrate and (stage != 6 or horizon != 2 or reset):
        raise ValueError('Calibration requires pretrained S6 two-step evaluation')
    if crossfit_reader and (len(batches) != 3 or horizon != 2):
        raise ValueError('Cross-fitted reading requires three batches and two steps')
    folds = [(held, tuple(group for group in batches if group != held)) for held in batches]
    if calibrate or crossfit_reader:
        folds += [(held, (source,)) for held in batches for source in batches if source != held]
    moments, variance_diagnostics = {}, []
    crossfit_midpoints = {}
    if variance_update or crossfit_reader:
        folds.sort(key=lambda fold: len(fold[1]))
    for held, train_batches in folds:
        train = np.array([batch_of[unit] in train_batches for unit, _ in windows])
        assess = np.array([batch_of[unit] == held for unit, _ in windows])
        groups = np.array([(str(batch_of[unit]), str(unit if external_design is not None else day))
                           for unit, day in windows])[train]
        weight = t(np.full(train.sum(), 1 / train.sum()))
        for seed in (7, 17, 29):
            encoded = encoded_by_seed[seed if reset else 7]
            ztrain = np.stack([z for (unit, _), z in encoded.items() if batch_of[unit] in train_batches])
            center, scale = ztrain.mean(0), ztrain.std(0).clip(min=1e-4)
            lat = [np.stack([(encoded[batch, day + offset] - center) / scale for batch, day in windows])
                   for offset in range(horizon + 1)]
            states = list(map(t, lat))
            a = states[0]
            for arm in (('bptt',) if calibrate or crossfit_reader else ('bptt', 'direct')):
                torch.manual_seed(seed)
                transition = Transition(a.shape[1], context[0].shape[1]).to(device)
                optimizer = torch.optim.AdamW(transition.parameters(), lr=.002, weight_decay=.01)
                for _ in range(1000):
                    optimizer.zero_grad(set_to_none=True)
                    if horizon == 2:
                        loss = training_step(transition, transition, arm, a[train], states[1][train],
                                             states[2][train], context[0][train], context[1][train], weight)
                    else:
                        current = a[train]
                        errors = []
                        for target, condition in zip(states[1:], context):
                            source = a[train] if arm == 'direct' else current
                            current = transition(source, condition[train])
                            errors.append((current - target[train]).square())
                        loss = (weight * torch.stack(errors).sum(0).mean(1)).sum()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(transition.parameters(), 5.)
                    optimizer.step()
                with torch.no_grad():
                    generated = [a]
                    for condition in context:
                        generated.append(transition(a if arm == 'direct' else generated[-1], condition))
                    if calibrate:
                        terminal_updates = {str(w): transition(
                            generated[1].lerp(states[1], w), context[1]).cpu().numpy()
                                            for w in (0., .25, .5, .75, 1.)}
                    if crossfit_reader:
                        midpoint = generated[1].cpu().numpy()
                        if len(train_batches) == 1:
                            crossfit_midpoints[seed, train_batches[0], held] = midpoint[assess] * scale + center
                        else:
                            left, right = train_batches
                            crossfit = midpoint.copy()
                            for source, predicted_batch in ((left, right), (right, left)):
                                select = np.array([batch_of[unit] == predicted_batch for unit, _ in windows])
                                crossfit[select] = (crossfit_midpoints[seed, source, predicted_batch] - center) / scale
                    if variance_update:
                        primary = np.stack([encoded[unit, day + 1] for unit, day in windows])
                        secondary = np.stack([replicate[unit, day + 1] for unit, day in windows])
                        observation = .5 * np.square(primary - secondary)
                        forecast = generated[1].cpu().numpy() * scale + center
                        forecast_error = np.square(forecast - secondary)
                        if len(train_batches) == 1:
                            moments[seed, train_batches[0], held] = forecast_error[assess]
                        else:
                            left, right = train_batches
                            total = np.concatenate([moments[seed, left, right],
                                                    moments[seed, right, left]]).mean(0) / scale**2
                            noise = observation[train].mean(0) / scale**2
                            process = np.maximum(total - noise, 0.)
                            diagonal = process / np.maximum(process + noise, 1e-8)
                            scalar = process.sum() / max((process + noise).sum(), 1e-8)
                            for name, gain in [('variance_scalar', scalar), ('variance_diagonal', diagonal)]:
                                middle = generated[1].lerp(states[1], t(gain))
                                terminal_updates[name] = transition(middle, context[1]).cpu().numpy()
                            variance_diagnostics.append(dict(
                                batch=held, seed=seed, calibration_windows=int(train.sum()),
                                observation_ms=float(noise.mean()), process_ms=float(process.mean()),
                                scalar_gain=float(scalar), median_diagonal=float(np.median(diagonal)),
                                zero_diagonal=int(np.count_nonzero(diagonal == 0)),
                                held_bag_disagreement_ms=float((observation[assess] / scale**2).mean()),
                                held_forecast_vs_bag_ms=float((forecast_error[assess] / scale**2).mean())))
                for leg in ((2,) if horizon == 2 else range(1, horizon + 1)):
                    y, reference = labels[leg - 1], references[leg - 1]
                    for task, target, persistence in [('absolute', y, initial), ('disjoint_delta', y - reference, initial - reference)]:
                        def candidate(coordinates, values):
                            fitted = probe.Ridge(np.c_[schedule[train], coordinates[train]], target[train], groups, 100, schedule.shape[1])
                            return fitted(np.c_[schedule, values])
                        common = np.stack([target[train & (schedule[:, i] == 1)].mean(0)
                                           for i in schedule_index])
                        predictions = dict(common=common, persistence=persistence,
                                           observed=candidate(lat[leg - 1], lat[leg - 1]),
                                           predicted=candidate(lat[leg - 1], generated[leg - 1].cpu().numpy()),
                                           no_first_update=candidate(lat[leg - 1], lat[0]),
                                           rollout=candidate(lat[leg], generated[leg].cpu().numpy()))
                        if calibrate:
                            predictions.update({f'update_{w}': candidate(lat[2], z)
                                                for w, z in terminal_updates.items()})
                        if crossfit_reader and len(train_batches) == 2:
                            predictions.update(predicted_fit=candidate(midpoint, midpoint),
                                               crossfit_predicted=candidate(crossfit, midpoint))
                        errors = {name: float(np.square(estimate[assess][:, mask] - target[assess][:, mask]).mean())
                                  for name, estimate in predictions.items()}
                        assert all(np.isfinite(value) for value in errors.values())
                        row = dict(batch=held, seed=seed, arm=arm, task=task, mse=errors)
                        if external_design is not None:
                            row['unit_mse'] = {
                                unit: {name: float(np.square(estimate[index, mask] - target[index, mask]).mean())
                                       for name, estimate in predictions.items()}
                                for index, (unit, _) in enumerate(windows) if assess[index]}
                        if horizon > 2:
                            row['step'] = leg
                        if calibrate or crossfit_reader:
                            row['train_batches'] = list(train_batches)
                        result.append(row)
    return dict(stage=stage, encoder='random' if reset else 'pretrained', batches=batches,
                windows=len(windows), horizon=horizon, measured_genes=int(mask.sum()), metrics=result,
                **({'variance_diagnostics': variance_diagnostics} if variance_update else {}))


if __name__ == '__main__':
    root, checkpoint, axis, probe_dir, output = map(Path, sys.argv[1:6])
    result = evaluate(root, int(sys.argv[6]), checkpoint, axis, probe_dir,
                      '--reset' in sys.argv[7:], horizon=3 if '--three-step' in sys.argv[7:] else 2,
                      calibrate=bool({'--calibrate', '--variance-update', '--crossfit-reader'} & set(sys.argv[7:])),
                      variance_update='--variance-update' in sys.argv[7:],
                      crossfit_reader='--crossfit-reader' in sys.argv[7:])
    output.write_text(json.dumps(result, indent=2) + '\n')
