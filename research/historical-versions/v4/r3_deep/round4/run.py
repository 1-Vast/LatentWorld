"""Evaluate fixed archived therapeutic-condition endpoints on held-out cell lines."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


SEEDS = (7, 17, 29)
STEPS = (40, 100, 200, 400)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge(x, y, alpha):
    gram = x @ x.T + alpha * np.eye(len(x))
    return x.T @ np.linalg.solve(gram, y)


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2, axis=1))


def cosine(actual, predicted):
    norm = np.linalg.norm(actual, axis=1) * np.linalg.norm(predicted, axis=1)
    return np.divide(np.sum(actual * predicted, axis=1), norm,
                     out=np.zeros(len(actual)), where=norm > 1e-12)


class Head(nn.Module):
    def __init__(self, width, conditions, shared):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 12))
        self.action = nn.Linear(conditions, 12, bias=False)
        self.readout = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, width))
        self.shared = shared

    def forward(self, source, condition):
        latent = self.encoder(source)
        action = self.action(condition)
        if self.shared:
            changed = latent + action * (1 + latent)
        else:
            changed = latent + action
        return self.readout(changed) - self.readout(latent)


def train_neural(x, a, y, control, train, validation, test, arm, seed):
    torch.manual_seed(seed)
    x, a, y, controls = [torch.from_numpy(t.astype(np.float32)) for t in (x, a, y, control)]
    model = Head(x.shape[1], a.shape[1], arm != 'additive_latent')
    pretrain = {}
    if arm in ('shared_pretrained', 'shared_pseudowell'):
        decoder = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, x.shape[1]))
        optimizer = torch.optim.AdamW(list(model.encoder.parameters()) + list(decoder.parameters()), lr=.003)
        random = torch.Generator().manual_seed(seed + 2026)
        losses = []
        for _ in range(12):
            sum_error = 0.0
            seen = 0
            for indices in torch.randperm(len(controls), generator=random).split(256):
                current = controls[indices]
                mask = torch.rand(current.shape, generator=random) < .25
                reconstruction = decoder(model.encoder(current.masked_fill(mask, 0)))
                loss = (reconstruction[mask] - current[mask]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                sum_error += len(current) * float(loss.detach())
                seen += len(current)
            losses.append(sum_error / seen)
        pretrain = dict(epochs=12, controls=len(controls), first_mse=losses[0], last_mse=losses[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    choices = []
    for step in range(1, STEPS[-1] + 1):
        loss = (model(x[train], a[train]) - y[train]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in STEPS:
            with torch.no_grad():
                valid = rmse(y[validation].numpy(), model(x[validation], a[validation]).numpy()).mean()
                snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
                choices.append((float(valid), step, snapshot))
    valid, step, snapshot = min(choices, key=lambda option: option[0])
    model.load_state_dict(snapshot)
    with torch.no_grad():
        delta = model(x[test], a[test]).numpy()
        reference = model(x[test], torch.zeros_like(a[test]))
        if torch.count_nonzero(reference):
            raise ValueError('Reference action did not cancel exactly')
    return delta, dict(steps=step, validation_rmse=valid, pretrain=pretrain)


def split_cases(labels):
    lines, replicates = labels[:, 0], labels[:, 1]
    for held in sorted(set(lines)):
        train = np.flatnonzero((lines != held) & (replicates == 'rep1'))
        validation = np.flatnonzero((lines != held) & (replicates == 'rep2'))
        tests = np.flatnonzero(lines == held)
        if (len(train), len(validation), len(tests)) != (88, 88, 88):
            raise ValueError('Well split support changed')
        yield held, train, validation, tests


def conditioned_average(source, actions, shift, train, tests, nearest):
    result = []
    for i in tests:
        matching = train[np.all(actions[i] == actions[train], axis=1)]
        if len(matching) != 2:
            raise ValueError('Registered contrast missing a training line')
        if nearest:
            distance = np.linalg.norm(source[matching] - source[i], axis=1)
            matching = matching[np.argmin(distance):][:1]
        result.append(shift[matching].mean(axis=0))
    return np.stack(result)


def benchmark(data, swap_test_labels, diagnostics):
    torch.set_num_threads(1)
    labels = data['well_labels']
    observed, source = data['observed'], data['reference']
    control, control_groups = data['control_cells'], data['control_cell_groups']
    drug, dose = labels[:, 4], labels[:, 5]
    drug_ids, inv_drug = np.unique(drug, return_inverse=True)
    dose_ids, inv_dose = np.unique(dose, return_inverse=True)
    actions = np.column_stack((np.eye(len(drug_ids))[inv_drug], np.eye(len(dose_ids))[inv_dose]))
    initial_shift = observed - source
    rows, choices, predictions, support = [], [], {}, {}
    for held, train, validation, test in split_cases(labels):
        shift = initial_shift.copy()
        if swap_test_labels:
            shift[test] = shift[test][::-1] + 1000
        training_shift = shift[train]
        scale = source[train].std(0).clip(min=.1)
        center = source[train].mean(0)
        xs = (source - center) / scale
        eligible = (control_groups[:, 0] != held) & (control_groups[:, 1] == 'rep1')
        pretrain = (control[eligible] - center) / scale
        chosen_controls = control_groups[eligible]
        pseudo = []
        random = np.random.default_rng(2026)
        for key in np.unique(chosen_controls, axis=0):
            available = pretrain[np.all(chosen_controls == key, axis=1)]
            pseudo.extend(available[random.integers(len(available), size=(64, 24))].mean(axis=1))
        distances = np.linalg.norm(xs[:, None] - xs[None, train], axis=-1).min(axis=1)
        support[held] = dict(train_controls=len(pretrain), pseudowells=len(pseudo),
                             validation_nearest=float(np.median(distances[validation])),
                             test_nearest=float(np.median(distances[test])))
        design = np.column_stack((np.ones(len(source)), xs / np.sqrt(source.shape[1]), actions))
        expanded = np.column_stack((design, (xs[:, :, None] * actions[:, None, :] /
                                              np.sqrt(source.shape[1])).reshape(len(source), -1)))
        grid = (.01, .1, 1., 10., 100.)
        fold = [
            ('persistence', 0, np.zeros_like(shift[test]), {}),
            ('mean_shift', 0, np.broadcast_to(training_shift.mean(0), shift[test].shape), {}),
            ('condition_shift', 0, conditioned_average(xs, actions, shift, train, test, False), {}),
            ('nearest_condition_shift', 0, conditioned_average(xs, actions, shift, train, test, True), {}),
        ]
        for name, features in [('additive_ridge', design), ('interaction_ridge', expanded)]:
            candidates = []
            for alpha in grid:
                coefficients = ridge(features[train], training_shift, alpha)
                valid = rmse(shift[validation], features[validation] @ coefficients).mean()
                candidates.append((float(valid), alpha, coefficients))
            valid, alpha, coefficients = min(candidates, key=lambda option: option[0])
            fold.append((name, 0, features[test] @ coefficients, dict(alpha=alpha, validation_rmse=valid)))
        neural = ['additive_latent', 'shared_scratch', 'shared_pretrained']
        if diagnostics:
            neural.append('shared_pseudowell')
        for arm in neural:
            for seed in SEEDS:
                corpus = np.stack(pseudo) if arm == 'shared_pseudowell' else pretrain
                delta, selection = train_neural(xs, actions, shift, corpus, train, validation, test, arm, seed)
                fold.append((arm, seed, delta, selection))
        if diagnostics:
            # A validation-selected global shrinkage probe asks whether residual direction is useful.
            best_interaction = next(item[3] for item in fold if item[0] == 'interaction_ridge')
            coefficients = ridge(expanded[train], training_shift, best_interaction['alpha'])
            valid_predictions = expanded[validation] @ coefficients
            mixes = (0., .125, .25, .5, .75, 1.)
            fraction = min(mixes, key=lambda weight: rmse(shift[validation], weight * valid_predictions).mean())
            fold.append(('shrunk_interaction', 0, fraction * (expanded[test] @ coefficients),
                         dict(fraction=fraction, alpha=best_interaction['alpha'])))
        for name, seed, delta, selection in fold:
            choices.append(dict(line=held, arm=name, seed=seed, **selection))
            predictions[held + '__' + name + '__' + str(seed)] = delta
            error = rmse(shift[test], delta)
            direction = cosine(shift[test], delta)
            for i, e, c in zip(test, error, direction, strict=True):
                line, replicate, plate, well = labels[i, :4]
                rows.append(dict(line=line, replicate=replicate, plate=plate, well=well, arm=name, seed=seed,
                                 cells=int(data['cell_counts'][i]), rmse=float(e), delta_cosine=float(c)))
    return rows, choices, predictions, support


def summarise(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['arm'], row['line'], row['replicate'], row['seed']].append(row)
    arm_line = defaultdict(list)
    by_replicate = []
    for (arm, line, replicate, seed), values in sorted(grouped.items()):
        means = {metric: float(np.mean([v[metric] for v in values])) for metric in ('rmse', 'delta_cosine')}
        by_replicate.append(dict(arm=arm, line=line, replicate=replicate, seed=seed, **means))
        arm_line[arm, line].append(means)
    by_line = defaultdict(dict)
    for (arm, line), values in sorted(arm_line.items()):
        by_line[arm][line] = {metric: float(np.mean([v[metric] for v in values]))
                              for metric in ('rmse', 'delta_cosine')}
    macro = {arm: {metric: float(np.mean([v[metric] for v in lines.values()]))
                   for metric in ('rmse', 'delta_cosine')} for arm, lines in by_line.items()}
    return {'macro': macro, 'line': by_line, 'replicate': by_replicate}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--swap-test-labels', action='store_true')
    parser.add_argument('--diagnostics', action='store_true')
    args = parser.parse_args()
    with np.load(args.data) as data:
        rows, choices, prediction, support = benchmark(data, args.swap_test_labels, args.diagnostics)
        archive_sha = str(data['archive_sha256'])
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(archive_sha256=archive_sha, input_sha256=sha256(args.data),
                  script_sha256=sha256(Path(__file__)), numpy=np.__version__, torch=str(torch.__version__),
                  well_rows=len(rows), diagnostics=args.diagnostics, support=support, tuning=choices, **summarise(rows))
    (args.out / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (args.out / 'unit_scores.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / 'predictions.npz', **prediction)
