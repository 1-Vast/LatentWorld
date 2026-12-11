"""Recover only measured D3 RNA for the exact single-barcode families held in counts."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os

import h5py
import numpy as np

from http_h5 import ByteFile, PAGE, fetch
from prepare import column


def prime(raw, offsets, rows):
    # Request distinct source pages in parallel before the h5py slicing pass.
    pages=set()
    for key in ('data','indices'):
        node=raw[key]; width=node.chunks[0]
        tiles=set()
        for row in rows:
            tiles.update(range(offsets[row]//width,(offsets[row+1]-1)//width+1))
        for tile in sorted(tiles):
            entry=node.id.get_chunk_info_by_coord((int(tile*width),))
            pages.update(range(entry.byte_offset//PAGE,(entry.byte_offset+entry.size-1)//PAGE+1))
    print('Early RNA source pages',len(pages),flush=True)
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(fetch,sorted(pages)): pass


def prepare():
    counts=dict(np.load('clades-counts.npz',allow_pickle=False)); rows=counts['origin_rows']; groups=counts['origin_family']
    with h5py.File(ByteFile(),'r') as h:
        raw=h['raw/X']; offsets=raw['indptr'][:].astype('int64')
        prime(raw,offsets,rows)
        var=h['raw/var']; print('Var',list(var),dict(var.attrs),flush=True)
        gene_names=column(var,'Gene')
        with open('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv') as f:
            formal=list(csv.DictReader(f,delimiter='\t'))
        symbols=[e['gene_symbol'] for e in formal]; ids=[e['gene_id'] for e in formal]
        source={g:k for k,g in enumerate(gene_names)}
        assert len(source)==len(gene_names), 'duplicate gene labels require resolution'
        mapped=[(i,source[k]) for i,(g,e) in enumerate(zip(symbols,ids)) for k in [g if g in source else e] if k in source]
        assert len(mapped)>1000, (len(mapped),gene_names[:10])
        selected=np.array([src for _,src in mapped]); select_i=np.array([i for i,_ in mapped]); gc=len(selected)
        genes=np.asarray(symbols)[select_i]; gene_ids=np.asarray(ids)[select_i]
        rna=np.zeros((len(rows),gc)); sums=[]; originals=[]; maxima=[]; integer=[]
        full=np.zeros(len(gene_names)); obs_totals=h['obs/total_counts'][:][rows]
        for i,row in enumerate(rows):
            s=slice(offsets[row],offsets[row+1]); vals=raw['data'][s].astype(float); column_idx=raw['indices'][s]
            assert np.all(vals>=0) and np.isfinite(vals).all() and len(vals)==len(set(column_idx)), (i,vals.min())
            full.fill(0);full[column_idx]=vals
            rna[i]=full[selected];sums.append(vals.sum());maxima.append(vals.max());integer.append(np.max(abs(vals-vals.round())))
            originals.append(np.expm1(vals).sum() if vals.max()<25 else -1.)
        sums=np.array(sums); originals=np.array(originals); maxima=np.array(maxima)
        if max(integer)<1e-5:
            scaling='raw integer counts → log1p(CP10k) using sum over all 21,924 raw genes'
            rna=np.log1p(1e4*rna/sums[:,None])
        elif np.max(np.abs(originals/1e4-1))<.005:
            scaling='raw.X values already log1p(CP10k), confirmed by per-cell sum(expm1)'
        elif np.max(abs(sums/1e4-1))<.005:
            scaling='raw.X already CP10k; applied log1p'
            rna=np.log1p(rna)
        elif np.max(np.abs(originals/obs_totals-1))<.01:
            scaling='raw.X log1p raw UMI → inverse, normalize to 10k, log1p'
            rna=np.log1p(1e4*np.expm1(rna)/originals[:,None])
        else:
            raise ValueError(('unresolved expression units',max(integer),sums[:5],originals[:5],maxima[:5],obs_totals[:5]))
        x=np.zeros((len(counts['unit']),gc));np.add.at(x,groups,rna); x/=np.bincount(groups)[:,None]
        assert (counts['n'][:,0,:].sum(1)==np.bincount(groups)).all() and np.isfinite(x).all()
        x=x.astype('float32'); full_x=np.zeros((len(x),len(formal)),dtype=x.dtype)
        mask=np.zeros(len(formal),dtype=bool);mask[select_i]=True;full_x[:,mask]=x
        counts.update(x=x,genes=genes,gene_id=gene_ids,x_2048=full_x,observed_gene_mask=mask,
                      formal_genes=np.asarray(symbols),formal_gene_ids=np.asarray(ids))
        np.savez_compressed('clades.new.npz',**counts)
        os.replace('clades.new.npz','clades.npz')
        d=dict(json.load(open('counts.json')),expression=scaling, formal_genes=len(formal),matched_genes=gc,
               x_shape=list(x.shape),source_obs_umi_range=[float(min(obs_totals)),float(max(obs_totals))],
               range_log_inverse_sum=[float(min(originals)),float(max(originals))],input_time='Day3 only',
               donor_count=1,cross_culture='not established',status='complete')
        open('audit.json','w').write(json.dumps(d,indent=2));print(json.dumps(d,indent=2),flush=True)


if __name__=='__main__': prepare()
