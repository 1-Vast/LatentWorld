"""Compare frozen source representations with one predictor on identical populations."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from src.world.config import WorldConfig
from src.world.encoder import GeneEncoder


def kg_ridge(source, future, train, test):
    t = source[train]
    center, scale = t.mean(0), t.std(0)
    x = (source - center) / np.where(scale > 1e-5, scale, 1)
    K = x @ x[train].T / x.shape[1]
    y = future[train]
    return K[test] @ np.linalg.solve(K[train] + np.eye(len(t)), y - y.mean(0)) + y.mean(0)


@torch.inference_mode()
def run(root, tag, out):
    d = root / ('cuomo' if tag == 'cuomo' else 'jerber_cp10k')
    start, end = ('day0', 'day3') if tag == 'cuomo' else ('D11', 'D52')
    foldinfo = json.loads((root / 'data_audit.json').read_text())['jerber']['rotations']['strict_donor_pool']
    x, donors, groups, stage, measured, genes = [
        np.load(d / (key + '.npy'), mmap_mode='r') for key in
        ('x', 'donor', 'group', 'stage', 'observed', 'genes')]
    se = np.load(root / ('se_' + tag + '.npy'), mmap_mode='r')
    assert len(se) == len(x)
    mask = torch.from_numpy(measured.copy()).cuda()
    device = mask.device
    torch.manual_seed(71)
    config = WorldConfig.small(x.shape[1], anchor_programs=False)
    random = GeneEncoder(config).to(device).eval()
    frozen = GeneEncoder(config).to(device).eval()
    cp = root / 'r22_jepa_7' / 'best.pt'
    weights = torch.load(cp, map_location='cpu', weights_only=True)
    frozen.load_state_dict({k[len('encoder.'):]: v for k,v in weights.items() if k.startswith('encoder.')}, strict=True)
    cells = defaultdict(list)
    for i in np.flatnonzero((stage == start) | (stage == end)):
        cells[donors[i],groups[i],stage[i]].append(i)
    keys = sorted({(a,b) for a,b,s in cells if s == start and min(len(cells[a,b,start]),len(cells.get((a,b,end),()))) >= 10})
    X = defaultdict(list)
    Y, sources, ends, ids = [], [], [], []
    input_max = 0.
    with h5py.File(root / ('se_' + tag + '.h5ad')) as h:
        csr = h['X']
        ptr = csr['indptr'][:]
        np.testing.assert_array_equal(h['var/_index'].asstr()[:], genes[measured])
        for donor,group in keys:
            whole = cells[donor,group,start]
            chosen = np.asarray(whole)[np.linspace(0,len(whole)-1,min(128,len(whole)),dtype=int)]
            xi = np.array(x[chosen],dtype=np.float32)
            # Check SE input values and ordering on both ends of every origin sample.
            for row,arr in ((chosen[0],xi[0]),(chosen[-1],xi[-1])):
                a,b = ptr[row:row+2]
                sr = np.zeros(measured.sum(),np.float32)
                sr[csr['indices'][a:b]] = csr['data'][a:b]
                diff = np.abs(arr[measured] * (np.log(2) if tag=='cuomo' else 1.) - sr)
                input_max = max(input_max,float(diff.max()))
            X['RNA'].append(xi[:,measured].mean(0))
            X['SE'].append(np.asarray(se[chosen]).mean(0))
            source = torch.from_numpy(xi).to(device).unsqueeze(0)
            for name, encoder in [('native',frozen),('random',random)]:
                X[name].append(encoder(source,mask.expand_as(source))[0][0].mean(0).cpu().numpy())
            target_ids=cells[donor,group,end]
            Y.append(x[target_ids][:,measured].mean(0))
            sources.append(len(chosen)); ends.append(len(target_ids))
            ids.append(chosen)
    assert input_max < 2e-5
    X={k:np.asarray(v,np.float64) for k,v in X.items()}; Y=np.asarray(Y,np.float64)
    D,G=np.array(keys).T
    if tag=='cuomo':
        folds=[(np.where(~np.isin(D, sorted(set(D))[k::5]))[0],np.where(np.isin(D, sorted(set(D))[k::5]))[0]) for k in range(5)]
    else:
        folds=[(np.where(~np.isin(D,r['test_donors']) & ~np.isin(G,r['test_pools']))[0],
                np.where(np.isin(D,r['test_donors']) & np.isin(G,r['test_pools']))[0]) for r in foldinfo]
    arr=dict(Y=Y,D=D,G=G,**X,source_ids=np.concatenate(ids),source_sizes=sources)
    rows=defaultdict(list); used=[]
    for fold,(train,test) in enumerate(folds):
        if not len(test): continue
        assert not set(D[test]) & set(D[train])
        if tag=='jerber': assert not set(G[test]) & set(G[train])
        used.extend(test.tolist())
        arr[f'train_{fold}']=train; arr[f'test_{fold}']=test
        predictions={name:kg_ridge(v,Y,train,test) for name,v in X.items()}
        predictions['common']=np.broadcast_to(Y[train].mean(0),(len(test),Y.shape[1]))
        for name,p in predictions.items():
            arr[f'p_{fold}_{name}']=p
            rows[name].extend(zip(D[test].tolist(),np.mean((p-Y[test])**2,axis=1)**.5))
    ids_used=np.unique(used)
    scores={name:float(np.mean([np.mean([v for d,v in row if d==key]) for key in sorted(set(d for d,_ in row))])) for name,row in rows.items()}
    np.savez_compressed(out / (tag+'.npz'),**arr)
    return dict(scores=scores,eligible=len(keys),test_records=len(used),unique_pairs=len(ids_used),
                test_donors=len(set(D[ids_used])),test_pools=len(set(G[ids_used])),horizon=[start,end],
                held_source_cells=int(sum(np.asarray(sources)[ids_used])),held_endpoint_cells=int(sum(np.asarray(ends)[ids_used])),
                passed_source_check_max=input_max,source_checkpoint=hashlib.sha256(cp.read_bytes()).hexdigest(),
                observed_genes=int(measured.sum()),dims={k:v.shape[1] for k,v in X.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True); torch.set_num_threads(1)
    metrics={tag:run(args.root,tag,args.out) for tag in ['cuomo','jerber']}
    (args.out/'representation.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics))
