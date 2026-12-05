"""Split sister cells in the raw LARRY archive without using their expression."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import mmread

ROOT = Path('/root/autodl-tmp')
ARCHIVE = ROOT / 'lcw_three_tests_20261202a'
PANEL = ROOT / 'lcw_stage3_evidence_20261202c/inputs/eval-panel.npz'
LUNG = ROOT / 'lcw_functional_branch30_20261203'


def clone_panel():
    sys.path.insert(0, str(ARCHIVE))
    from larry_panel import chunks

    data = np.load(PANEL)
    ids, gene, arms = (data[k] for k in ('clone', 'gene_idx', 'arms'))
    source = ARCHIVE / 'larry-source'
    meta = pd.read_csv(source / 'metadata.txt.gz', sep='\t')
    matrix = mmread(source / 'clone_matrix.mtx.gz').tocsc()
    single = np.diff(matrix.indptr) == 1
    clone = np.full(len(meta), -1)
    clone[single] = matrix.indices[matrix.indptr[:-1][single]]
    group = np.full(matrix.shape[0], -1)
    group[ids] = np.arange(len(ids))
    day = meta['Time point'].to_numpy()
    condition = meta['Cytokine condition'].to_numpy()
    stage = np.full(len(meta), -1)
    stage[day == 2] = 0
    for j, (t, arm) in enumerate([(4, arms[0]), (4, arms[1]), (6, arms[0]), (6, arms[1])], 1):
        stage[(day == t) & (condition == arm)] = j
    valid = single & (stage >= 0)
    sim = np.full(len(meta), -1)
    ids_by_stage = 5*group[clone[valid]] + stage[valid]
    rng = np.random.default_rng(86831)
    members = np.flatnonzero(valid)
    order = rng.permutation(len(members))
    order = order[np.argsort(ids_by_stage[order], kind='stable')]
    unit = ids_by_stage[order]
    starts = np.r_[True, unit[1:] != unit[:-1]]
    offset = np.maximum.accumulate(np.where(starts, np.arange(len(unit)), 0))
    sim[members[order]] = 2*unit + (np.arange(len(unit)) - offset) % 2
    count = np.bincount(sim[valid], minlength=10*len(ids)).reshape(len(ids),5,2)
    np.testing.assert_array_equal(count.sum(2), data['count'])
    look = np.full(25289, -1)
    look[gene] = np.arange(len(gene))
    sums = np.zeros((len(ids)*10, len(gene)))
    for i,j,value in chunks():
        keep = valid[i] & (look[j] >= 0)
        np.add.at(sums, (sim[i[keep]], look[j[keep]]), value[keep])
    sums = sums.reshape(len(ids),5,2,-1)
    np.testing.assert_allclose(sums.sum(2)/np.maximum(data['count'][:,:,None],1),data['x'],atol=1e-6)
    np.savez_compressed('clone-halves.npz', half=sums/np.maximum(count[:,:,:,None],1), count=count)


def lung_panel():
    sys.path.insert(0, str(LUNG))
    from panel import expr, load

    lines, genes, actions, x, par, mid, groups, receipt = load(LUNG)
    raw=LUNG/'raw'
    fn=raw/'dtp_rna.gz'
    if not fn.exists():
        fn=raw/'dtpRNA.get.gz'
    header, matrix = expr(fn)
    exprs = np.stack([matrix[g] for g in genes],axis=1)
    replicate=np.full((len(lines),2,3,len(genes)),np.nan)
    for i,name in enumerate(lines):
        for j,cond in enumerate(('DMSO','osi_DTP')):
            cols=sorted(np.flatnonzero(np.char.startswith(header.astype(str),name+'_'+cond+'_')),key=lambda t: header[t])
            if cols:
                assert len(cols)==3
                replicate[i,j]=exprs[cols]
    np.testing.assert_allclose(replicate[:,0].mean(1),par)
    np.testing.assert_allclose(replicate[:,1].mean(1),mid)
    rows=[]
    for menu,(line,_,_,choices,y) in enumerate(groups):
        rows.extend((menu,line,int(a),float(v)) for a,v in zip(choices,y))
    import json
    Path('menus.json').write_text(json.dumps(rows))
    np.savez_compressed('lung.npz',genes=genes,lines=lines,x=x,replicate=replicate)


if __name__=='__main__':
    lung_panel()
    clone_panel()
