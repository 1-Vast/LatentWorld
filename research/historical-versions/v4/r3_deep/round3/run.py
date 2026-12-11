"""Pretrain matched cell encoders using reconstruction with and without a temporal objective."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Encoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 12))


def main(args):
    torch.set_num_threads(2)
    receipt = json.loads(args.archive.with_suffix('.json').read_text())
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != receipt['archive_sha256']:
        raise ValueError('Archive checksum differs')
    with np.load(args.archive) as data:
        x, population = data['x'], data['population']
    groups = receipt['populations']
    sizes = [int((population == group['population']).sum()) for group in groups]
    if sizes != [group['cells'] for group in groups]:
        raise ValueError('Population membership differs')
    cell_split = np.array([group['split'] for group in groups])[population]
    train, valid = [np.flatnonzero(cell_split == split) for split in ('train', 'validation')]
    center, scale = x[train].mean(0), x[train].std(0).clip(min=.05)
    device = torch.device(args.device)
    scaled = torch.from_numpy((x - center) / scale).to(device)
    valid_x = scaled[valid]
    valid_rng = torch.Generator(device=device).manual_seed(20261201)
    valid_mask = torch.rand(valid_x.shape, generator=valid_rng, device=device) < .25
    train_pop = {(group['line'], group['day']): group['population'] for group in groups if group['split'] == 'train'}
    train_members = {i: np.flatnonzero(population == i) for i in train_pop.values()}
    train_means = {i: x[indices].mean(0) for i, indices in train_members.items()}
    means = np.stack(list(train_means.values()))
    mean_center = means.mean(0)
    basis = np.linalg.svd(means - mean_center, full_matrices=False)[2][:8].T
    pc_scale = ((means - mean_center) @ basis).std(0).clip(min=.05)
    pairs = [(pop, target, day, end-day) for (line,day),pop in sorted(train_pop.items())
             for end in range(day + 1, 4) if (target := train_pop.get((line,end))) is not None]
    target = torch.from_numpy(np.stack([(train_means[j]-mean_center) @ basis / pc_scale for _,j,_,_ in pairs])).to(device)
    condition = torch.tensor([[day/3, horizon/3] for _,_,day,horizon in pairs], dtype=torch.float32, device=device)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in (7, 17, 29):
        for arm in ('reconstruct', 'predictive'):
            torch.manual_seed(seed)
            shuffle = np.random.default_rng(seed)
            sample = np.random.default_rng(seed + 90)
            mask_rng = torch.Generator(device=device).manual_seed(seed + 21)
            encoder = Encoder().to(device)
            decoder = nn.Linear(12, 256).to(device)
            # The source day and horizon are covariates rather than encoded cell features.
            head = nn.Sequential(nn.Linear(14, 32), nn.Tanh(), nn.Linear(32, 8)).to(device)
            optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), lr=.001)
            temporal_optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=.001)
            for epoch in range(1, 36):
                running, count = 0., 0
                for idx in np.array_split(shuffle.permutation(train), int(np.ceil(len(train)/256))):
                    batch = scaled[idx]
                    mask = torch.rand(batch.shape, generator=mask_rng, device=device) < .25
                    prediction = decoder(encoder(batch.masked_fill(mask, 0)))
                    loss = (prediction[mask] - batch[mask]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    running += float(loss.detach()) * int(mask.sum())
                    count += int(mask.sum())
                temporal_loss = None
                if arm == 'predictive':
                    batch_indices = np.stack([sample.choice(train_members[i], 16, replace=len(train_members[i]) < 16) for i,_,_,_ in pairs])
                    batch = scaled[batch_indices]
                    encoded = encoder(batch).mean(1)
                    loss = (head(torch.cat((encoded, condition), 1))-target).square().mean()
                    temporal_optimizer.zero_grad(set_to_none=True)
                    (.3*loss).backward()
                    temporal_optimizer.step()
                    temporal_loss = float(loss.detach())
                with torch.no_grad():
                    estimate = decoder(encoder(valid_x.masked_fill(valid_mask, 0)))
                    valid_loss = float((estimate[valid_mask] - valid_x[valid_mask]).square().mean())
                rows.append(dict(arm=arm, seed=seed, epoch=epoch, train_mse=running/count,
                                 validation_mse=valid_loss, train_temporal_mse=temporal_loss))
            values = dict(center=center, scale=scale)
            for index, layer in enumerate((encoder[0], encoder[2]), start=1):
                values[f'w{index}'] = layer.weight.detach().cpu().numpy().T
                values[f'b{index}'] = layer.bias.detach().cpu().numpy()
            np.savez(args.out/f'{arm}_{seed}.npz', **values)
            print(arm, seed, rows[-1], flush=True)
    with (args.out/'learning_curves.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    summary = dict(archive_sha256=receipt['archive_sha256'], training_cells=len(train), validation_cells=len(valid),
                   training_units=sorted({g['unit'] for g in groups if g['split']=='train'}),
                   validation_units=sorted({g['unit'] for g in groups if g['split']=='validation'}),
                   training_pairs=len(pairs), epochs=35, torch=str(torch.__version__), device=str(device),
                   gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
                   checkpoint_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.glob('*.npz')})
    (args.out/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    main(parser.parse_args())
