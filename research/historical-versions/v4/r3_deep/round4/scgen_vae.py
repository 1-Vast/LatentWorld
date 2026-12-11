"""Reproduce scGen's variational objective and latent mean arithmetic on archived wells."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run import SEEDS, STEPS, cosine, rmse, sha256, split_cases, summarise


KL_WEIGHT = 0.00005


def block(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.BatchNorm1d(width), nn.LeakyReLU(), nn.Dropout(.1),
                         nn.Linear(width, width), nn.BatchNorm1d(width), nn.LeakyReLU(), nn.Dropout(.1))


class VAE(nn.Module):
    def __init__(self, inputs, width, latent):
        super().__init__()
        self.encoder = block(inputs, width)
        self.location = nn.Linear(width, latent)
        self.log_variance = nn.Linear(width, latent)
        self.decoder = nn.Sequential(block(latent, width), nn.Linear(width, inputs))

    def loss(self, x):
        features = self.encoder(x)
        location = self.location(features)
        log_variance = self.log_variance(features).clamp(-15, 15)
        sample = location + torch.exp(.5 * log_variance) * torch.randn_like(location)
        residual = (x - self.decoder(sample)).square().sum(dim=1)
        kl = .5 * (location.square() + log_variance.exp() - 1 - log_variance).sum(dim=1)
        return (.5 * residual + .5 * KL_WEIGHT * kl).mean()

    @torch.no_grad()
    def endpoints(self, source, target, match, train):
        latent_source = self.location(self.encoder(source))
        latent_target = self.location(self.encoder(target[train]))
        shift = latent_target - latent_source[train]
        displacement = (match @ shift) / match.sum(dim=1, keepdim=True)
        changed = self.decoder(latent_source + displacement)
        anchored = source + changed - self.decoder(latent_source)
        return {'scgen_vae': changed, 'anchored_scgen_vae': anchored}


def compare(data, alter_test, width):
    source = torch.tensor(data['reference'], dtype=torch.float32)
    observed = torch.tensor(data['observed'], dtype=torch.float32)
    labels = data['well_labels']
    rows, choices, archive = [], [], {}
    for held, train, valid, test in split_cases(labels):
        target = observed.clone()
        if alter_test:
            target[test] = target[test[::-1].copy()] + 1000
        # Match recorded action labels, with two training cell lines per condition.
        match = torch.as_tensor((labels[:, None, 4:] == labels[None, train, 4:]).all(axis=-1), dtype=torch.float32)
        assert torch.all(match.sum(dim=1) == 2)
        corpus = torch.cat((source[train], target[train]))
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = VAE(source.shape[1], width, 10)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
            candidates = []
            for step in range(1, STEPS[-1] + 1):
                model.train()
                optimizer.zero_grad()
                loss = model.loss(corpus)
                loss.backward()
                optimizer.step()
                if step in STEPS:
                    model.eval()
                    endpoints = model.endpoints(source, target, match, train)
                    for arm, endpoint in endpoints.items():
                        error = float(rmse(target[valid].numpy(), endpoint[valid].numpy()).mean())
                        candidates.append((arm, error, step, endpoint[test].numpy().copy()))
            for arm in ('scgen_vae', 'anchored_scgen_vae'):
                _, valid_error, step, endpoint = min((entry for entry in candidates if entry[0] == arm),
                                                       key=lambda entry: entry[1])
                choices.append(dict(arm=arm, held=held, seed=seed, step=step, validation_rmse=valid_error))
                archive[f'{arm}__{held}__{seed}'] = endpoint
                baseline = source[test].numpy()
                truth = target[test].numpy()
                for i, error, direction in zip(test, rmse(truth, endpoint),
                                               cosine(truth - baseline, endpoint - baseline), strict=True):
                    line, replicate, plate, well = labels[i, :4]
                    rows.append(dict(line=line, replicate=replicate, plate=plate, well=well, arm=arm,
                                     seed=seed, rmse=float(error), delta_cosine=float(direction)))
    return rows, choices, archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--swap-test-labels', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.data) as data:
        rows, tuning, archive = compare(data, args.swap_test_labels, args.width)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(source_sha256=sha256(args.data), code_sha256=sha256(Path(__file__)), width=args.width,
                  torch=str(torch.__version__), kl_weight=KL_WEIGHT, tuning=tuning, **summarise(rows))
    (args.out / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (args.out / 'unit_scores.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / 'predictions.npz', **archive)
