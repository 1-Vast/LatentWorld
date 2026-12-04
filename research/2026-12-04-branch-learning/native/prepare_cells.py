"""Recover each observed source and intermediate cell in the frozen real LARRY panel."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.io import mmread

SOURCE = Path('/root/autodl-tmp/lcw_three_tests_20261202a')
PANEL = Path('/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz')
DIGEST = '853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719'


def main():
    assert hashlib.sha256(PANEL.read_bytes()).hexdigest() == DIGEST
    sys.path.insert(0, str(SOURCE))
    from larry_panel import chunks
    meta = pd.read_csv(SOURCE/'larry-source/metadata.txt.gz', sep='\t')
    sparse = mmread(SOURCE/'larry-source/clone_matrix.mtx.gz').tocsc()
    unique = np.diff(sparse.indptr) == 1
    member = np.full(len(meta), -1)
    member[unique] = sparse.indices[sparse.indptr[:-1][unique]]
    with np.load(PANEL, allow_pickle=False) as f:
        count = f['count']
        mid = (count[:, 1:3] > 0).all(1)
        end = (count[:, 3:5] > 0).all(1)
        keep = (count[:, 0] > 0) & (mid | end)
        ids, genes, arms = f['clone'][keep], f['gene_idx'], f['arms']
        truth, count, mid, end = f['x'][keep], count[keep], mid[keep], end[keep]
        names = f['gene']
    assert (len(ids), mid.sum(), end.sum(), (mid & end).sum()) == (143,114,44,15)
    stages = np.full(len(meta), -1)
    days = meta['Time point'].to_numpy()
    cond = meta['Cytokine condition'].to_numpy()
    stages[days == 2] = 0
    for j,(day, arm) in enumerate([(4,arms[0]),(4,arms[1]),(6,arms[0]),(6,arms[1])],1):
        stages[(days == day)&(cond == arm)] = j
    selected = unique & np.isin(member, ids) & (stages >= 0)
    cells = np.flatnonzero(selected)
    rows = np.full(len(meta), -1)
    rows[cells] = np.arange(len(cells))
    cols = np.full(25289, -1)
    cols[genes] = np.arange(len(genes))
    values = np.zeros((len(cells),len(genes)),dtype=np.float32)
    for i,j,v in chunks():
        use = selected[i] & (cols[j] >= 0)
        np.add.at(values, (rows[i[use]],cols[j[use]]),v[use])
    group = np.searchsorted(ids,member[cells])
    assert np.array_equal(ids[group], member[cells])
    stages = stages[cells]
    totals = np.zeros(truth.shape)
    np.add.at(totals,(group,stages),values)
    observed = np.bincount(5*group+stages,minlength=5*len(ids)).reshape(len(ids),5)
    np.testing.assert_array_equal(observed,count)
    np.testing.assert_allclose(totals/np.maximum(count[...,None],1),truth,atol=2e-6)
    folds = np.zeros(len(ids),int)
    for key in np.unique(2*mid+end):
        rows = np.flatnonzero(2*mid+end==key)
        rows = sorted(rows,key=lambda i: hashlib.sha256(f'v4-outer/{ids[i]}'.encode()).digest())
        folds[rows] = np.arange(len(rows))%5
    np.savez_compressed('cells.npz',values=values,cell_indices=cells,group=group,stage=stages,
                        count=count,ids=ids,gene=names,arms=arms,target=truth,fold=folds)
    print('reconstructed',len(values),'single cells',len(ids),'independent clones',flush=True)


if __name__=='__main__':
    main()
