"""Align author expression matrices with official individual/timing metadata."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import rdata

CATALOG=Path('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv')
OLD=Path('/root/autodl-tmp/lcw_observable_core.U3A2KJXe')


def annotation(path):
    result={}
    with gzip.open(path,'rt') as f:
        for row in csv.reader(f,delimiter='\t'):
            if not row:continue
            if row[0]=='ID_REF' or row[0]=='!series_matrix_table_begin':break
            if row[0] in ('!Sample_geo_accession','!Sample_title'):
                result[row[0]]=row[1:]
            if row[0]=='!Sample_characteristics_ch1':
                key=row[1].split(':',1)[0].lower()
                result[key]=[v.split(':',1)[-1].strip() for v in row[1:]]
    return result


def localhour(s):
    try:
        hh,mm=s.split(':');return float(hh)+float(mm)/60
    except ValueError:return np.nan


def main():
    b=Path('blob.api').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+bytes([0])+b).hexdigest()=='90a89986f189480604097751e7bbcd5683131cb4'
    d=rdata.conversion.convert(rdata.parser.parse_file('blob.api'))
    expr=d['all.expr']
    author_genes=list(expr.coords['dim_0'].values)
    author_cols=list(expr.coords['dim_1'].values)
    with CATALOG.open() as f:
        genes=[r for r in csv.DictReader(f,delimiter='\t')]
    with gzip.open('GSE113883.gz','rt') as f:
        table=csv.reader(f,delimiter='\t'); rnacols=next(table)[1:]
        rnapanel={};gset={g['gene_id'] for g in genes}
        for row in table:
            id=row[0].split('__')[-1].split('.')[0]
            if id in gset:rnapanel[id]=np.log2(1+np.array(row[1:],float))
    common=[g for g in genes if g['gene_symbol'] in author_genes and g['gene_id'] in rnapanel]
    receipt={'one_or_more_source_gene_observations':len(common),'sources':{}}
    matrix=expr.values[[author_genes.index(g['gene_symbol']) for g in common]].T
    for series in ('GSE56931','GSE48113','GSE39445','GSE113883'):
        meta=annotation(Path('113meta.gz') if series=='GSE113883' else OLD/(series+'-slice.gz'))
        ids=meta['!Sample_title' if series=='GSE113883' else '!Sample_geo_accession']
        good=np.array([i for i,s in enumerate(ids) if s in (rnacols if series=='GSE113883' else author_cols)])
        if series=='GSE56931':
            donor=np.array(meta['patient']); seg=np.array(['continuous']*len(donor))
            phase=np.array(meta['hour'],float); t=24*np.array(meta['day'],float)+phase
        elif series=='GSE113883':
            donor=np.array(meta['subjectid']);seg=np.array(['constant routine']*len(donor))
            phase=np.array([localhour(v) for v in meta['local_time']]); t=np.array(meta['hour'],float)
        else:
            early=series=='GSE39445'
            donor=np.array(meta['subject'])
            # The forced-desynchrony study has a mislabeled T7 in BB0121.
            # Protocol day and time-point together identify the physical segment.
            seg=np.array(meta['sleepprotocol' if early else 'day sample was taken in protocol'])
            phase=np.array([localhour(v) for v in meta['timesampletaken' if early else 'time sample taken']])
            seq=np.array([float(v) if v.replace('.','').isdigit() else np.nan for v in meta['hoursawake' if early else 'time point']])
            good=good[np.isfinite(phase[good])&np.isfinite(seq[good])]
            t=np.full(len(donor),np.nan)
            for g,k in set(zip(donor[good],seg[good])):
                idx=good[(donor[good]==g)&(seg[good]==k)]
                idx=idx[np.argsort(seq[idx])]
                assert len(set(seq[idx]))==len(idx)
                t[idx]=phase[idx[0]]+np.r_[0,np.cumsum(np.diff(phase[idx])%24)]
        samples=[ids[i] for i in good]
        if series=='GSE113883':
            xx=np.stack([rnapanel[g['gene_id']] for g in common]).T[[rnacols.index(s) for s in samples]]
        else:
            xx=matrix[[author_cols.index(s) for s in samples]]
        # Gene presence only. Missing expression measurements are never evaluation labels.
        valid=np.isfinite(xx).all(0)
        assert np.isfinite(t[good]).all()
        np.savez_compressed(series+'-panel.npz',x=xx[:,valid],donor=donor[good],phase=phase[good],
                            hours=t[good],segment=seg[good],sample=samples,
                            genes=np.array([g['gene_id'] for g in common])[valid])
        receipt['sources'][series]={'samples':len(good),'donors':sorted(set(donor[good])),
                                    'genes':int(valid.sum()),'segments':sorted(set(seg[good]))}
    Path('input-receipt.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=='__main__':main()
