"""Extend the five-study C2C12 panel with GSE1984, using the shared gene universe."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[2] / '2026-12-03-reliability10' / 'sources' / 'muscle'
sys.path.insert(0, str(PREVIOUS))
from build_panel import series


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    args = p.parse_args()
    old_name = args.previous / 'muscle_5study_0_24_48_rank.npz'
    with np.load(old_name) as old:
        prior = {k: old[k] for k in old.files}
    meta, expr = series(args.data / 'GSE1984_series_matrix.txt.gz')
    with gzip.open(args.data / 'GPL81.annot.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            if line.startswith('!platform_table_begin'):
                break
        annotations = pd.read_csv(f, sep='\t', comment='!', usecols=['ID', 'Gene symbol'], dtype=str)
    annotation = annotations.set_index('ID')['Gene symbol'].dropna()
    assert annotation.index.is_unique
    annotation = annotation[annotation.str.fullmatch(r'[A-Za-z0-9_.-]+') & ~annotation.isin(['---','NA'])]
    symbols = expr.groupby(expr.index.map(annotation)).median()
    genes, columns, _ = np.intersect1d(prior['genes'], symbols.index, return_indices=True)
    genes = genes.astype(str)
    times = prior['times']
    assert list(times) == [0, 24, 48] and len(genes) > 1000
    selected = {0: ['GSM35356','GSM35359'], 24: ['GSM35354','GSM35357'], 48: ['GSM35352','GSM35361']}
    rows = pd.read_csv(PREVIOUS / 'selected_samples.tsv', sep='\t').query('time_h in @times').to_dict('records')
    rep = np.full((6, 3, 3, len(genes)), np.nan, np.float32)
    # The frozen ranks are a strictly monotone encoding of the previous samples with exact ties preserved.
    # Re-ranking on the new intersection gives the same ranks as starting from the native values.
    def percentiles(v):
        return (rankdata(v, method='average', axis=-1) - .5) / len(genes)
    rep[:5] = percentiles(prior['rep'][..., columns])
    rids = np.full(rep.shape[:-1], '', dtype='<U32')
    rids[:5] = prior['replicate_ids']
    for j, t in enumerate(times):
        ids = selected[t]
        v = symbols.loc[genes, ids].to_numpy().T
        assert np.isfinite(v).all()
        rep[-1, j, :2] = percentiles(v)
        rids[-1, j, :2] = ids
        for k, gsm in enumerate(ids):
            i = meta['!Sample_geo_accession'][0].index(gsm)
            title = meta['!Sample_title'][0][i]
            desc = meta['!Sample_description'][0][i]
            assert f'-con-{t}h-' in title
            assert desc == ('C2C12 cells in growth medium' if t == 0 else f'C2C12 cells in differentiation medium for {t} hours')
            rows.append(dict(study='GSE1984', time_h=t, within_time_replicate_index=k, gsm=gsm, title=title,
                             matrix_column=gsm, paired_across_times=False, description=desc))
    df = pd.DataFrame(rows)
    assert len(df) == df.gsm.nunique() == 51
    df.to_csv(HERE / 'muscle_6study_samples.tsv', sep='\t', index=False, na_rep='NA')
    out = args.data / 'muscle_6study_0_24_48_rank.npz'
    np.savez_compressed(out, x=np.nanmean(rep, axis=2), rep=rep, times=times, genes=genes,
                        ids=np.append(prior['ids'], 'GSE1984_study_trajectory'),
                        groups=np.append(prior['groups'], 'GSE1984'), replicate_ids=rids)
    with np.load(out) as check:
        assert np.array_equal(np.nanmean(check['rep'], axis=2), check['x'])
        assert np.array_equal(np.isfinite(check['rep']).all(axis=-1), check['replicate_ids'] != '')
    manifest = {'file': out.name, 'shape': list(rep.shape), 'sample_count': len(df), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                'previous_file': old_name.name, 'previous_sha256': hashlib.sha256(old_name.read_bytes()).hexdigest(),
                'previous_genes': len(prior['genes']), 'new_study_mapped_genes': len(symbols), 'shared_genes': len(genes),
                'new_study_source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE1984',
                'inputs': [json.loads((args.data / (f + '.receipt.json')).read_text()) for f in ['GSE1984_series_matrix.txt.gz','GPL81.annot.gz']]}
    (HERE / 'muscle_6study_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(out, rep.shape, manifest['sha256'])


if __name__ == '__main__':
    main()
