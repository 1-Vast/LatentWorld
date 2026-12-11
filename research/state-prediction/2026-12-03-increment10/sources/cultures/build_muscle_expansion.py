"""Construct seven- and eight-study C2C12 panels from fixed gene annotations."""
import argparse
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from extend_muscle import HERE, PREVIOUS, series


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    args = p.parse_args()
    data = args.data
    previous = args.previous / 'muscle_5study_0_24_48_rank.npz'
    with np.load(previous) as z:
        old = {k: z[k] for k in z.files}
    five = list(old['groups'])
    prior_genes = pd.Index(old['genes'])
    old_rows = pd.read_csv(PREVIOUS/'selected_samples.tsv', sep='\t').query('time_h <= 48')
    matrices, selections, inputs = {}, {}, []
    study_ids = ['GSE69451', 'GSE151218', 'GSE312993']
    for study in study_ids:
        name = study + '_series_matrix.txt.gz'
        inputs.append(data/name)
        meta, expr = series(data/name)
        if study == 'GSE69451':
            annot = data/'GPL6246.annot.gz'
            inputs.append(annot)
            with gzip.open(annot, 'rt', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('!platform_table_begin'):
                        break
                mapping = pd.read_csv(f, sep='\t', comment='!', usecols=['ID','Gene symbol'], dtype=str)
            mapping = mapping.set_index('ID')['Gene symbol'].dropna()
            mapping = mapping[mapping.str.fullmatch(r'[A-Za-z0-9_.-]+') & ~mapping.isin(['---','NA'])]
            matrices[study] = expr.groupby(expr.index.astype(str).map(mapping)).median()
        elif study == 'GSE151218':
            fn = data/'archs4_gse151218_6samples.zip'
            inputs.append(fn)
            with zipfile.ZipFile(fn) as z:
                assert z.testzip() is None
                expr = pd.read_csv(z.open('matrix.tsv'),sep='\t',index_col=0,keep_default_na=False)
            # Uppercase service symbols must be unique on both sides for exact case-insensitive matching.
            alias = pd.Series(prior_genes, index=prior_genes.str.upper())
            alias = alias[~alias.index.duplicated(keep=False)]
            expr = expr.loc[~expr.index.duplicated(keep=False)].rename(index=alias.to_dict())
            matrices[study] = expr.loc[expr.index.isin(alias.values)]
        else:
            annot = args.previous/'GSE224489_feature_to_gene.tsv.gz'
            fn = data/'GSE312993_Raw_counts_FLNCKO.txt.gz'
            inputs.extend([annot, fn])
            features = pd.read_csv(annot, sep='\t')
            features['ensembl'] = features.feature_id.str.extract(r'^(ENSMUSG[0-9]+)(?:\.|\|)',expand=False)
            pairs = features[['ensembl','gene']].dropna().drop_duplicates()
            mapping = pairs.loc[~pairs.ensembl.duplicated(keep=False)].set_index('ensembl').gene
            expr = pd.read_csv(fn,sep='\t',index_col=0)
            matrices[study] = expr.groupby(expr.index.map(mapping)).median()
        selected = []
        for i, (gsm, title) in enumerate(zip(meta['!Sample_geo_accession'][0],meta['!Sample_title'][0])):
            col = gsm
            if study == 'GSE69451':
                m = re.fullmatch(r'(Undifferentiated|Day [12] of differentiation), biological rep([12]) \[Undiff-Day_2 dataset\]',title)
                if not m:
                    continue
                day = 0 if m[1] == 'Undifferentiated' else int(m[1][4])
                assert any(row[i] == f'time: Day {day} of differentiation' for row in meta['!Sample_characteristics_ch1'])
            elif study == 'GSE151218':
                m = re.fullmatch(r'(GM|DM_24h|DM_48h)_DMSO_[AB]',title)
                if not m:
                    continue
                day = {'GM':0,'DM_24h':1,'DM_48h':2}[m[1]]
            else:
                m = re.fullmatch(r'C2C12, WT, day([012]), rep([1-5])',title)
                if not m:
                    continue
                day = int(m[1]); col = f'WT_day{day}_{m[2]}'
                assert any(row[i] == 'genotype: Wild type' for row in meta['!Sample_characteristics_ch1'])
            assert col in matrices[study].columns
            selected.append(dict(study=study,time_h=day*24,gsm=gsm,title=title,matrix_column=col,paired_across_times=False))
        selections[study] = pd.DataFrame(selected)
        selections[study]['within_time_replicate_index'] = selections[study].groupby('time_h').cumcount()

    outputs = []
    for extra in [study_ids[:2], study_ids]:
        groups = five + extra
        genes = prior_genes
        for study in extra:
            genes = genes.intersection(matrices[study].index,sort=False)
        ng = len(genes)
        assert ng>5000
        rows = pd.concat([old_rows]+[selections[k] for k in extra],ignore_index=True)
        max_reps = rows.groupby(['study','time_h']).size().max()
        rep = np.full((len(groups),3,max_reps,ng),np.nan,np.float32)
        rids = np.full(rep.shape[:-1],'',dtype='<U32')
        cols = prior_genes.get_indexer(genes)
        rep[:5,:,:3] = (rankdata(old['rep'][...,cols],axis=-1)-.5)/ng
        rids[:5,:,:3] = old['replicate_ids']
        for i, study in enumerate(extra,5):
            for j, t in enumerate([0,24,48]):
                sub = selections[study].query('time_h == @t')
                count = len(sub)
                expr = matrices[study].loc[genes,sub.matrix_column].to_numpy().T
                assert np.isfinite(expr).all() and count == (4 if study == 'GSE312993' else 2)
                rep[i,j,:count] = (rankdata(expr,axis=-1)-.5)/ng
                rids[i,j,:count] = sub.gsm
        assert rows.gsm.nunique()==len(rows)==(rids!='').sum()
        out = data/f'muscle_{len(groups)}study_0_24_48_rank.npz'
        np.savez_compressed(out,x=np.nanmean(rep,axis=2),rep=rep,genes=genes.to_numpy(dtype=str),times=old['times'],
                            groups=np.array(groups),ids=np.array([s+'_study_trajectory' for s in groups]),replicate_ids=rids)
        with np.load(out) as z:
            assert np.array_equal(np.nanmean(z['rep'],axis=2),z['x']) and np.isfinite(z['x']).all()
            assert np.array_equal(np.isfinite(z['rep']).all(axis=-1),z['replicate_ids']!='')
        rows.to_csv(HERE/f'muscle_{len(groups)}study_samples.tsv',sep='\t',index=False)
        outputs.append(dict(file=out.name, shape=list(rep.shape), samples=len(rows), groups=groups,
                            sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    receipts = []
    for path in [previous]+inputs:
        rec = Path(str(path)+'.receipt.json')
        receipts.append(json.loads(rec.read_text()) if rec.is_file() else dict(file=path.name,
                        bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (HERE/'muscle_expansion_manifest.json').write_text(json.dumps(dict(outputs=outputs,inputs=receipts), indent=2)+'\n',encoding='utf-8')
    print(outputs)


if __name__ == '__main__':
    main()
