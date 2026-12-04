"""Re-read the four day-7 author H5MU libraries and recompute donor endpoints."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from multiome_read import RangedFile


def endpoint(task):
    donor, panel = task
    with RangedFile(donor,7) as source, h5py.File(source) as data:
        rna=data['mod/rna']; counts=rna['raw/X']; ptr=counts['indptr'][:193]
        labels=[g.split('.')[0] for g in rna['raw/var/gene_ids'].asstr()[:]]
        matched={g:i for i,g in enumerate(panel)}
        gene_index=np.array([matched.get(g,-1) for g in labels])
        assert sum(gene_index>=0)==len(panel)
        ix=counts['indices'][:ptr[-1]]; values=counts['data'][:ptr[-1]].astype(float)
        assert np.all(values>=0) and np.all(values==np.floor(values))
        observed=np.zeros((192,len(panel)))
        bar=rna['obs/_index'].asstr()[:192]
        folder=Path('/root/autodl-tmp/lcw_paired_tau_pilot/pretrain/GSE305370')
        meta=np.load(folder/f'{donor}-7-meta.npz')
        np.testing.assert_array_equal(bar,meta['barcode'])
        for row in range(192):
            sl=slice(ptr[row],ptr[row+1]); v=values[sl]; idx=gene_index[ix[sl]]; ok=idx>=0
            np.add.at(observed[row],idx[ok],v[ok]); observed[row]=np.log1p(observed[row]*10000/v.sum())
        return donor,observed.mean(0),source.transferred


if __name__=='__main__':
    run=Path(sys.argv[1]); archive=np.load(run/'pred.npz'); donors=archive['donors'].astype(str)
    with ProcessPoolExecutor(4) as pool:
        records=list(pool.map(endpoint,[(d,archive['genes']) for d in donors]))
    truth=np.stack([r[1] for r in records]); report=json.loads((run/'result.json').read_text())
    diff=[]
    for name,s in report['score'].items():
        e=archive[name]-truth; each=np.mean(e**2,axis=1)**.5
        pair=[np.mean((e[i]-e[j])**2)**.5 for i in range(len(donors)) for j in range(i)]
        diff.extend(abs(each-s['per_donor']));diff.extend((abs(each.mean()-s['mean']),abs(np.mean(pair)-s['pair_difference'])))
    print(json.dumps(dict(public_donors=donors.tolist(),nuclei=len(donors)*192,genes=truth.shape[1],
        checked_scores=len(diff),bytes_read=sum(r[2] for r in records),
        max_truth_difference=float(abs(archive['truth'][:,-1]-truth).max()),max_score_difference=float(max(diff))),indent=2))
