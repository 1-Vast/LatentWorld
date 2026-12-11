import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch import nn


INPUT_HASH = '9b87cf7ad47af83499263b30b4882b8c8035392595a3244c899c10b01fef8054'
MANIFEST_HASH = '6c6ce0b2d3f757b050eb02668e18a7a21871641d330b9421035e80be3cf85388'
ALPHAS = (.01, .1, 1., 10., 100.)
SEEDS = (7, 17, 29)
NEURAL = ('attention', 'free_hybrid', 'protected_hybrid', 'masked_attention')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source, output):
    if digest(source) != MANIFEST_HASH:
        raise ValueError('Unexpected source manifest')
    records = json.loads(source.read_text(encoding='utf-8-sig'))['records']
    payload = {
        'manifest_sha256': MANIFEST_HASH,
        'split': [r['split'] for r in records],
        'group': [r['unit_id'] for r in records],
    }
    output.write_text(json.dumps(payload, sort_keys=True) + '\n', encoding='utf-8')


def scale(values):
    return values.std(axis=0).clip(min=1e-8)


def ridge(design, target, alpha):
    mean = target.mean(axis=0)
    weights = np.linalg.solve(design.T @ design + alpha * np.eye(design.shape[1]),
                              design.T @ (target - mean))
    return weights, mean


class Attention(nn.Module):
    def __init__(self, arm, linear, projection):
        super().__init__()
        self.embed = nn.Linear(9, 16)
        self.position = nn.Parameter(torch.randn(8, 16) * .05)
        self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.readout = nn.Linear(16, 1)
        self.linear = linear
        self.projection = projection
        self.hybrid = arm in ('free_hybrid', 'protected_hybrid')

    def encode(self, tokens):
        embedded = self.embed(tokens) + self.position
        mixed = self.attn(embedded, embedded, embedded, need_weights=False)[0]
        return self.norm(embedded + mixed)

    def forward(self, features):
        tokens, linear_features = features
        residual = self.readout(self.encode(tokens)).squeeze(-1) @ self.projection
        return self.linear(linear_features) + residual if self.hybrid else residual


def main(args):
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if digest(args.data) != INPUT_HASH:
        raise ValueError('Unexpected source arrays')
    metadata = json.loads(args.splits.read_text(encoding='utf-8-sig'))
    if metadata['manifest_sha256'] != MANIFEST_HASH:
        raise ValueError('Unexpected manifest provenance')
    groups = np.asarray(metadata['group'])
    split = np.asarray(metadata['split'])
    train, valid, test = (np.flatnonzero(split == name) for name in ('train', 'validation', 'test'))
    separate = [set(groups[i]) for i in (train, valid, test)]
    if [len(i) for i in (train, valid, test)] != [70, 6, 18] or [len(s) for s in separate] != [1, 1, 3]:
        raise ValueError('Unexpected split counts')
    if len(set.union(*separate)) != 5:
        raise ValueError('Dependency group overlap')
    data = np.load(args.data)
    if not (np.all(data['action'] == 1) and np.all(data['reference_action'] == 0)):
        raise ValueError('Unexpected condition encoding')
    source, future = data['source_mean'], data['target_mean']
    source_rna, future_rna = data['source_rna_mean'].copy(), data['target_rna_mean'].copy()
    delta, delta_rna = future - source, future_rna - source_rna
    if args.check_labels:
        delta[test] += 1000
        future_rna[test] -= 1000
    cov = data['source_covariance']
    mu = (source - source[train].mean(0)) / scale(source[train])
    ii, jj = np.triu_indices(8)
    cov_upper = cov[:, ii, jj]
    cu = (cov_upper - cov_upper[train].mean(0)) / scale(cov_upper[train])
    cov_tokens = np.zeros_like(cov)
    cov_tokens[:, ii, jj] = cu
    cov_tokens[:, jj, ii] = cu
    raw_cov = (cov - cov[train].mean(0)) / np.sqrt(np.mean(cov[train] ** 2))
    flat = np.column_stack((mu, cu))
    rna = (source_rna - source_rna[train].mean(0)) / scale(source_rna[train])
    dmean, dscale = delta[train].mean(0), scale(delta[train])
    fit_target = (delta - dmean) / dscale
    readout, intercept = ridge(fit_target[train], delta_rna[train], .1)
    latent_design = np.concatenate((mu[:, None, :] * np.eye(8)[None, :, :], raw_cov), axis=-1)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float64, device=device)

    tflat, trna = tensor(flat), tensor(rna)
    tlinear, ttoken = tensor(latent_design), tensor(np.concatenate((mu[..., None], cov_tokens), axis=-1))
    tdelta, tsource = tensor(fit_target), tensor(source_rna)
    treadout, toffset = tensor(readout), tensor(intercept)

    def decoded(predict, indices):
        return tsource[indices] + predict(indices) @ treadout + toffset

    def scores(predict, indices):
        prediction = predict(indices).detach().cpu().numpy()
        rmse = np.sqrt(np.mean((prediction - future_rna[indices]) ** 2, axis=1))
        units = {g: float(rmse[groups[indices] == g].mean()) for g in sorted(set(groups[indices]))}
        return float(np.mean(list(units.values()))), units, rmse, prediction

    def linear(weights, mean, features):
        w, b = tensor(weights), tensor(mean)
        return lambda i: features[i] @ w + b

    def kernel(x):
        training = x[train]
        distances = torch.cdist(training, training).square()
        bandwidth = torch.median(distances[distances > 0])
        return training, bandwidth, torch.exp(-distances / bandwidth)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    registered, rows, predictions = [], [], {}

    def record(name, seed, choice, predictor, seconds, params):
        valid_rmse = scores(predictor, valid)[0]
        test_rmse, units, errors, values = scores(predictor, test)
        predictions[f'{name}_{seed}'] = values
        latency = {}
        for label, indices in (('single', test[:1]), ('batch18', test)):
            indices = torch.as_tensor(indices, device=device)
            with torch.inference_mode():
                for _ in range(10):
                    predictor(indices)
                sync()
                timings = []
                for _ in range(5):
                    start = perf_counter()
                    for _ in range(100):
                        predictor(indices)
                    sync()
                    timings.append((perf_counter() - start) * 1e4)
            latency[label] = float(np.median(timings))
        registered.append(dict(arm=name, seed=seed, choice=choice, validation_rmse=valid_rmse,
                               test_rmse=test_rmse, component_rmse=units, fit_seconds=seconds,
                               prediction_microseconds=latency, head_values=params))
        rows.extend(dict(arm=name, seed=seed, record_index=int(i), unit_id=groups[i], rmse=float(err))
                    for i, err in zip(test, errors))

    record('persistence', 0, None, lambda i: tsource[i], 0, 0)
    constant = tensor(future_rna[train].mean(0))
    record('target_mean', 0, None, lambda i: constant.expand(len(i), -1), 0, 256)
    record('rna_mean_shift', 0, None, lambda i: tsource[i] + toffset, 0, 256)

    for name, features, x, targets, is_kernel, use_readout in (
        ('latent_ridge', tflat, flat, fit_target, False, True),
        ('latent_krr', tflat, flat, fit_target, True, True),
        ('direct_moment_ridge', tflat, flat, delta_rna, False, False),
        ('direct_moment_krr', tflat, flat, delta_rna, True, False),
        ('direct_rna_krr', trna, rna, delta_rna, True, False),
    ):
        start = perf_counter()
        if is_kernel:
            support, bandwidth, gram = kernel(features)
            y = tensor(targets[train])
        choices = []
        for alpha in ALPHAS:
            if is_kernel:
                mean = y.mean(0)
                weights = torch.linalg.solve(gram + alpha * torch.eye(len(train), device=device,
                                                                      dtype=gram.dtype), y - mean)
                def head(i, w=weights, b=mean, ref=support, bw=bandwidth, x=features):
                    return torch.exp(-torch.cdist(x[i], ref).square() / bw) @ w + b
                size = weights.numel() + mean.numel() + support.numel()
            else:
                weights, mean = ridge(x[train], targets[train], alpha)
                head = linear(weights, mean, features)
                size = weights.size + mean.size
            def predictor(i, h=head, use=use_readout):
                return decoded(h, i) if use else tsource[i] + h(i)
            choices.append((scores(predictor, valid)[0], alpha, predictor, size))
        _, alpha, predictor, size = min(choices, key=lambda row: row[0])
        record(name, 0, alpha, predictor, perf_counter() - start, size)

    start = perf_counter()
    designs = latent_design[train].reshape(-1, 16)
    y = fit_target[train].ravel()
    choices = []
    for alpha in ALPHAS:
        w = np.linalg.solve(designs.T @ designs + alpha * np.eye(16), designs.T @ y)
        weight = tensor(w)
        def structure(i, w=weight):
            return tlinear[i] @ w
        choices.append((scores(lambda i: decoded(structure, i), valid)[0], alpha, structure, w))
    _, alpha, structure, w = min(choices, key=lambda row: row[0])
    record('structured', 0, alpha, lambda i: decoded(structure, i), perf_counter() - start, len(w))
    structure_weight = tensor(w)
    covariance_field = raw_cov[train] @ w[8:]
    direction = np.linalg.svd(covariance_field, full_matrices=False)[2][0]
    observed_direction = direction @ readout
    dual_direction = readout @ observed_direction
    dual_direction /= np.linalg.norm(dual_direction)
    projection = np.eye(8) - np.outer(dual_direction, dual_direction)
    assert np.max(np.abs((projection @ readout) @ observed_direction)) < 1e-12

    for seed in SEEDS:
        for name in NEURAL:
            torch.manual_seed(seed)
            start = perf_counter()
            model = Attention(name, lambda x: x @ structure_weight,
                              tensor(projection if name == 'protected_hybrid' else np.eye(8)))
            model = model.to(device=device, dtype=torch.float64)
            train_tokens = ttoken[train]
            pretrain_losses = []
            if name == 'masked_attention':
                decoder = nn.Linear(16, 9).to(device=device, dtype=torch.float64)
                optimizer = torch.optim.AdamW(list(model.parameters()) + list(decoder.parameters()), lr=.005)
                generator = torch.Generator(device=device).manual_seed(seed + 1000)
                for step in range(1, 181):
                    mask_indices = torch.rand((len(train), 8), device=device, generator=generator).topk(2, dim=1).indices
                    mask = torch.zeros((len(train), 8), device=device, dtype=torch.bool)
                    mask.scatter_(1, mask_indices, True)
                    # Covariance is symmetric. Hide entries in visible rows that copy a masked column.
                    masked = train_tokens.masked_fill(mask[..., None], 0)
                    masked = torch.cat((masked[..., :1], masked[..., 1:].masked_fill(mask[:, None, :], 0)), dim=-1)
                    optimizer.zero_grad()
                    reconstruction = decoder(model.encode(masked))
                    loss = (reconstruction[mask] - train_tokens[mask]).square().mean()
                    loss.backward()
                    optimizer.step()
                    if step in (1, 180):
                        pretrain_losses.append(float(loss.detach()))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
            best = (float('inf'), None, None)
            for step in range(1, 181):
                optimizer.zero_grad()
                loss = (model((train_tokens, tlinear[train])) - tdelta[train]).square().mean()
                loss.backward()
                optimizer.step()
                if step in (30, 60, 120, 180):
                    model.eval()
                    with torch.no_grad():
                        error = scores(lambda i: decoded(lambda j: model((ttoken[j], tlinear[j])), i), valid)[0]
                    if error < best[0]:
                        best = error, step, {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.train()
            model.load_state_dict(best[2])
            model.eval()
            if name == 'protected_hybrid':
                with torch.no_grad():
                    residual = model((ttoken[valid], tlinear[valid])) - structure(valid)
                    assert ((residual @ treadout) @ tensor(observed_direction)).abs().max().item() < 1e-10
            sync()
            seconds = perf_counter() - start
            with torch.no_grad():
                record(name, seed, {'step': best[1], 'masked_loss': pretrain_losses},
                       lambda i: decoded(lambda j: model((ttoken[j], tlinear[j])), i), seconds,
                       sum(p.numel() for p in model.parameters()) + (16 if model.hybrid else 0))

    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'unit_scores.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out / 'predictions.npz', **predictions)
    result = {'source_sha256': INPUT_HASH, 'split_sha256': digest(args.splits), 'code_sha256': digest(Path(__file__)),
              'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
              'device': torch.cuda.get_device_name() if device.type == 'cuda' else platform.platform(),
              'readout_alpha': .1, 'readout_values': int(readout.size + intercept.size),
              'protected_direction': direction.tolist(), 'results': registered}
    (args.out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--splits', required=True, type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--check-labels', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.splits)
    else:
        if not (args.data and args.out):
            parser.error('--data and --out are required to run the comparison')
        main(args)
