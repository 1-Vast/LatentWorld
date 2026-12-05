"""Build D4 origin RNA and D9 recovered fate counts with exact author clonal labels."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

PANEL=Path('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv')


def main():
    meta=pd.read_csv('annotation.gz',index_col=0)
    assert meta.index.is_unique and not meta.isna().any().any()
    with PANEL.open() as f: genes=[r['gene_symbol'] for r in csv.DictReader(f,delimiter='\t')]
    keep=set(genes)
    with gzip.open('rawcounts.gz','rb') as f:
        cols=next(csv.reader([f.readline().decode()]))[1:]
        cols=[name.replace('.1_', '-1_') for name in cols]
        assert len(cols)==len(meta) and set(cols)==set(meta.index) and len(set(cols))==len(cols)
        mask=np.array([meta.at[col,'timepoint']=='d4' for col in cols])
        early=np.array(cols)[mask];total=np.zeros(mask.sum());panel={}
        for raw in f:
            gene,record=raw.split(b',',1)
            v=np.fromstring(record,sep=',',dtype=np.int32)
            assert len(v)==len(cols) and v.min()>=0
            e=v[mask];total+=e
            gene=gene.strip(b'"').decode()
            if gene in keep:
                assert gene not in panel
                panel[gene]=e.copy()
    assert np.all(total>0)
    ids=[g for g in genes if g in panel]
    x=np.log1p(np.stack([panel[g] for g in ids]).T*10000/total[:,None])
    row={key:i for i,key in enumerate(early)}
    labels=sorted(meta.loc[meta.timepoint=='d9','predicted.celltype'].unique())
    result=[]; xrows=[];yrows=[]
    for (exp,cond,clone), d in meta.groupby(['Experiment','condition','clone']):
        start=d.index[d.timepoint=='d4']
        end=d[d.timepoint=='d9']
        if not len(start) or len(end)<2:continue
        cnt=end['predicted.celltype'].value_counts()
        xrows.append(x[[row[k] for k in start]].mean(0))
        yrows.append([cnt.get(k,0) for k in labels])
        result.append([exp,cond,clone,len(start),len(end)])
    r=np.array(result); count=np.stack(yrows); expr=np.stack(xrows)
    assert len(set(r[:,2]))==len(r)
    np.savez_compressed('umbilical.npz',x=expr, y=count, groups=r[:,2],experiment=r[:,0],condition=r[:,1],
                       labels=labels,source_cells=r[:,3].astype(int),genes=ids)
    desc={'genes':len(ids),'classes':labels,'matched_cells':len(meta),'eligible_clones':len(r),
          'cohorts':{f'{e}/{c}':int(np.sum((r[:,0]==e)&(r[:,1]==c))) for e,c in sorted(set(map(tuple,r[:,:2])))},
          'overlap_across_protocols':int(len(set(meta.clone[meta.condition=='DMSO'])&set(meta.clone[meta.condition=='UM171']))),
          'overlap_across_experiments':int(len(set(meta.clone[meta.Experiment=='A'])&set(meta.clone[meta.Experiment=='B']))),
          'counts_sha256':hashlib.sha256(Path('rawcounts.gz').read_bytes()).hexdigest(),
          'annotation_sha256':hashlib.sha256(Path('annotation.gz').read_bytes()).hexdigest()}
    Path('data.json').write_text(json.dumps(desc,indent=2));print(desc,flush=True)


if __name__=='__main__':main()
