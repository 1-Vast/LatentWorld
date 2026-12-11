"""Held-out section comparison of matched neural spatial readouts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import torch
from torch import nn

from audit_data import column
from src.world.config import WorldConfig
from src.world.relations import SpatialRelation


class Readout(nn.Module):
    def __init__(self, n_visible, n_genes, n_hidden):
        super().__init__()
        config = WorldConfig.small(n_genes)
        self.center = nn.Linear(n_visible, 24)
        self.neighbor = nn.Linear(n_genes, 24)
        self.relation = SpatialRelation(config)
        self.output = nn.Sequential(nn.Linear(24 + config.width, 64), nn.GELU(), nn.Linear(64, n_hidden))

    def forward(self, central, neighbors, coordinates, use_neighbors):
        first = self.center(central)
        encoded = self.neighbor(neighbors)
        patch = torch.cat((first[:, None], encoded), dim=1)
        valid = torch.ones(patch.shape[:2], dtype=torch.bool, device=patch.device)
        visible = valid.clone()
        visible[:, 0] = False
        if not use_neighbors:
            visible.zero_()
        result, _, _ = self.relation(patch, valid, coordinates, visible=visible)
        return self.output(torch.cat((first, result[:, 0]), dim=-1))


def run(args):
    started = perf_counter()
    with h5py.File(args.data) as handle:
        obs, mat = handle['obs'], handle['X']
        section, donor, x_coord, y_coord = (column(obs[k]) for k in ('library_key','donor_id','x','y'))
        genes = column(handle['var/_index'])
        raw = csr_matrix((mat['data'][:], mat['indices'][:], mat['indptr'][:]), shape=tuple(mat.attrs['shape'])).toarray()
    coords = np.column_stack((x_coord, y_coord))
    sections = sorted(set(section))
    if len(sections) != 3 or len(set(zip(section, donor))) != 3 or not np.isfinite(coords).all():
        raise ValueError('Unexpected section identity or invalid coordinates')
    records = []
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        hidden = np.sort(rng.choice(len(genes), len(genes)//5, replace=False))
        keep = np.setdiff1d(np.arange(len(genes)), hidden)
        expr = np.log1p(1e3*raw/raw[:,keep].sum(1,keepdims=True).clip(min=1)).astype('float32')
        targets, actual, shuffled = {}, {}, {}
        for name in sections:
            cells = np.flatnonzero(section == name)
            cells = cells[rng.permutation(len(cells))]
            ref, masked = cells[:len(cells)//2], cells[len(cells)//2:]
            neighbors = ref[cKDTree(coords[ref]).query(coords[masked],k=8)[1]]
            targets[name] = masked
            actual[name] = neighbors
            shuffled[name] = neighbors[rng.permutation(len(neighbors))]
        for heldout in sections:
            training = [name for name in sections if name != heldout]
            centers = np.concatenate([targets[name] for name in training]+[targets[heldout]])
            n_train = len(centers)-len(targets[heldout])
            x = torch.as_tensor(expr[centers][:,keep],device=device)
            y = torch.as_tensor(expr[centers][:,hidden],device=device)
            for arm, adjacency in [('rna_only',actual),('structured',actual),('shuffled',shuffled)]:
                torch.manual_seed(seed)
                order = np.random.default_rng(seed+19)
                near = np.concatenate([adjacency[name] for name in training]+[adjacency[heldout]])
                model = Readout(len(keep),len(genes),len(hidden)).to(device)
                optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)
                curve = []
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                fit_started = perf_counter()

                def prediction(rows):
                    local = near[rows]
                    offsets = coords[local]-coords[centers[rows],None]
                    patch = np.concatenate((np.zeros_like(offsets[:,:1]), offsets),axis=1)
                    return model(x[rows],torch.as_tensor(expr[local],device=device),
                                 torch.as_tensor(patch,dtype=torch.float32,device=device),arm!='rna_only')

                for step in range(1,args.steps+1):
                    rows = order.integers(n_train,size=128)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (prediction(rows)-y[rows]).square().mean()
                    loss.backward()
                    optimizer.step()
                    if step == 1 or step % 100 == 0 or step == args.steps:
                        curve.append({'step':step,'train_batch_mse':float(loss.detach())})
                with torch.no_grad():
                    errors = torch.cat([(prediction(rows)-y[rows]).flatten().square()
                                        for rows in np.array_split(np.arange(n_train,len(centers)),32)])
                    rmse = float(errors.mean().sqrt())
                target = args.out/f'{seed}_{heldout}_{arm}.pt'
                torch.save(model.state_dict(),target)
                records.append(dict(seed=seed,section=heldout,arm=arm,rmse=rmse,train_cells=n_train,
                                    masked_cells=len(centers)-n_train,hidden_genes=genes[hidden].tolist(),
                                    parameters=sum(p.numel() for p in model.parameters()),curve=curve,
                                    seconds=perf_counter()-fit_started,peak_gpu_bytes=(torch.cuda.max_memory_allocated()
                                    if device.type=='cuda' else None),checkpoint_sha256=sha256(target.read_bytes()).hexdigest()))
    (args.out/'receipt.json').write_text(json.dumps(dict(records=records,data_sha256=sha256(args.data.read_bytes()).hexdigest(),
            script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),steps=args.steps,device=args.device,
            torch_version=str(torch.__version__),seconds=perf_counter()-started),allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--steps',type=int,default=500)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--seeds',type=int,nargs='+',default=[7,17,29])
    arguments = cli.parse_args()
    arguments.out.mkdir(parents=True,exist_ok=False)
    run(arguments)
