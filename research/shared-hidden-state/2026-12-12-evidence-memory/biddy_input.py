"""Prepare fold-isolated Biddy inputs from the registered CoSpar object.

Run from EM12 with `python -B biddy_input.py [--extra-days]`.
The predictor receives genes.npz and its fold's train.npz and query.npz.
Only the evaluator receives score.npz. The registry is for split auditing.
In copied packets, "row" is an opaque join key and is never a model feature.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.sparse import csr_matrix


SOURCE_SHA = 'c82506e9efa8cb0df759ac57a8db7f11e29d22160bbcc7cf21d1bd3cee3b3fb6'
SOURCE_BYTES = 157_238_222
FATES = ('Failed', 'Others', 'Reprogrammed')
EXPECTED_PAIRS = (7, 4, 4, 11, 6)
LIMIT = 500 * 1024**2


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1024**2),b''):
            h.update(block)
    return h.hexdigest()


def sparse(group):
    return csr_matrix((group['data'][:],group['indices'][:],group['indptr'][:]),
                      shape=tuple(group.attrs['shape']))


def labels(obs,key):
    values = obs['__categories'][key][:].astype(str)
    index = obs[key][:]
    if not ((0<=index)&(index<len(values))).all():
        raise ValueError(f'invalid categories for {key}')
    return values[index]


def registered_fold(column):
    digest = hashlib.sha256(f'Biddy2018-D0-{column}'.encode()).digest()
    return int.from_bytes(digest[:8],'big')%5


def extract(source,days):
    with h5py.File(source) as h:
        obs = h['obs']
        time = labels(obs,'time_info')
        state = labels(obs,'state_info')
        genes = h['var/_index'][:].astype(str)
        if '_index' in obs and len(np.unique(obs['_index'][:]))!=len(time):
            raise ValueError('duplicate source cell indices')
        x = sparse(h['X']).astype(np.float64)
        ancestor = sparse(h['obsm/X_clone_D0']).astype(bool)
    if x.shape!=(len(time),len(genes)) or ancestor.shape[0]!=len(time):
        raise ValueError('cell or gene axes do not align')
    if len(np.unique(genes))!=len(genes) or set(state)!=set(FATES):
        raise ValueError('unexpected gene or fate labels')
    if not np.isfinite(x.data).all() or (x.data<0.).any():
        raise ValueError('expected finite nonnegative CoSpar expression')
    ancestor.eliminate_zeros()
    if np.any(ancestor.getnnz(axis=1)>1):
        raise ValueError('ambiguous D0 ancestor on a cell row')
    x.data = np.log1p(x.data)

    d9 = time=='Day9'
    present = np.asarray(ancestor[d9].sum(axis=0)).ravel()
    columns = np.flatnonzero(present)
    # Randomize the blinded table order independently of the fold and outcomes.
    columns = np.random.default_rng(81404).permutation(columns)
    lineage = ancestor[:,columns].T.astype(np.float64).tocsr()
    means,counts = [],[]
    for day in (9,*days):
        take = time==f'Day{day}'
        if not take.any():
            raise ValueError(f'missing Day{day} in the source')
        membership = lineage[:,take]
        n = np.asarray(membership.sum(1)).ravel().astype(np.int32)
        total = (membership@x[take]).toarray()
        means.append((total/np.maximum(n,1)[:,None]).astype(np.float32))
        counts.append(n)
    late = time=='Day28'
    fate = (lineage[:,late]@(state[late,None]==np.array(FATES))).astype(np.int32)
    np.testing.assert_array_equal(fate.sum(1),counts[1+days.index(28)])
    fold = np.array([registered_fold(c) for c in columns],dtype=np.uint8)
    pair = fate.sum(1)>=2
    np.testing.assert_array_equal(np.bincount(fold[pair],minlength=5),EXPECTED_PAIRS)
    if int(counts[0][pair].sum())!=93 or int(fate[pair].sum())!=2116:
        raise ValueError('D9 paired cohort fails historical counts')
    return (genes,columns,fold,means[0],counts[0],np.stack(means[1:],axis=1),
            np.stack(counts[1:],axis=1),fate)


def packet(path,**arrays):
    np.savez_compressed(path,**arrays)
    if path.stat().st_size>LIMIT:
        raise ValueError(f'packet exceeds 500 MiB: {path}')


def prepare(source,output,days):
    if output.exists():
        raise FileExistsError(output)
    if source.stat().st_size!=SOURCE_BYTES or sha(source)!=SOURCE_SHA:
        raise ValueError(f'unregistered Biddy source: {source}')
    genes,columns,fold,x,origin_n,future_rna,future_n,fate = extract(source,days)
    row = np.arange(len(columns),dtype=np.int32)
    observed = future_n>0
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.biddy-input-',dir=output.parent) as temp:
        stage = Path(temp)/'packets'
        stage.mkdir()
        packet(stage/'genes.npz',genes=genes,days=np.array(days,dtype=np.int16),
               origin_day=np.int16(9),fate_names=np.array(FATES))
        packet(stage/'registry.npz',row=row,d0_column=columns,fold=fold,
               origin_n=origin_n,observed=observed,future_n=future_n)
        for j in range(5):
            folder = stage/f'fold{j}'
            folder.mkdir()
            tr,te = fold!=j,fold==j
            packet(folder/'train.npz',row=row[tr],x=x[tr],origin_n=origin_n[tr],
                   future_rna=future_rna[tr],future_n=future_n[tr],
                   observed=observed[tr],fate_counts=fate[tr])
            packet(folder/'query.npz',row=row[te],x=x[te],origin_n=origin_n[te])
            packet(folder/'score.npz',row=row[te],future_rna=future_rna[te],
                   future_n=future_n[te],observed=observed[te],fate_counts=fate[te])
        manifest = dict(source_sha256=SOURCE_SHA,origin_day=9,future_days=list(days),
                        published_processed_input=True,origin_ancestors=len(row),
                        late_pair_ancestors=int((fate.sum(1)>=2).sum()),
                        files={p.relative_to(stage).as_posix():sha(p)
                               for p in sorted(stage.rglob('*.npz'))})
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        stage.rename(output)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('incoming/biddy.h5ad'))
    parser.add_argument('--output',type=Path,default=Path('studies/biddy_input'))
    parser.add_argument('--extra-days',action='store_true',help='Also export D15 and D21 outcomes.')
    args = parser.parse_args()
    prepare(args.source,args.output,(12,15,21,28) if args.extra_days else (12,28))
