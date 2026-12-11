import json
from pathlib import Path
import sys

import numpy as np
import torch

from src.world.data import Archive, GeneStats
from src.world.training import load_world, read


root = Path(sys.argv[1])
archive = Archive(root / 'tabula_static.npz', 'static')
checkpoint = read(root / 'tabula_representation.pt', 'cuda')
model = load_world(checkpoint, 'cuda').eval()
stats = GeneStats(**checkpoint['stats'])
rng = np.random.default_rng(72)
torch.manual_seed(72)
sums = {}
with torch.inference_mode():
    for i in archive.indices('test'):
        source = archive.batch([i], stats, 'cuda', 32, rng)['source']
        x, observed, valid = source['x'], source['observed'], source['valid']
        keep = observed & valid[..., None]
        hide = torch.rand((*valid.shape, model.config.groups), device='cuda') < .35
        hide[..., 0] = False
        masked = hide[..., model.encoder.gene_groups] & keep
        latent = model.encoder(x, observed)[0]
        hidden_latent = model.encoder(x, observed, hide)[0]
        pred = model.decoder(latent)
        predicted_hidden = model.decoder(hidden_latent)
        values = torch.stack(((pred-x).square()[keep].sum(), x.square()[keep].sum(), keep.sum(),
                              (predicted_hidden-x).square()[masked].sum(), x.square()[masked].sum(), masked.sum()))
        donor = str(archive.groups[i])
        sums.setdefault(donor, np.zeros(6))
        sums[donor] += values.double().cpu().numpy()
result = []
for donor, (recon, mean, n, masked_recon, masked_mean, m) in sorted(sums.items()):
    assert n > 0 and m > 0
    result.append({'donor': donor, 'gene_cell_values': int(n), 'masked_gene_cell_values': int(m),
                   'recon_rmse': np.sqrt(recon/n), 'train_mean_rmse': np.sqrt(mean/n),
                   'masked_recon_rmse': np.sqrt(masked_recon/m), 'masked_train_mean_rmse': np.sqrt(masked_mean/m)})
(root / 'tabula_test.json').write_text(json.dumps({'scale': 'train-gene standardized log1p RNA',
    'stage': checkpoint['stage'], 'history': checkpoint['history'], 'program_semantics': checkpoint['program_semantics'],
    'test_donors': result}, indent=2, allow_nan=False) + '\n')
