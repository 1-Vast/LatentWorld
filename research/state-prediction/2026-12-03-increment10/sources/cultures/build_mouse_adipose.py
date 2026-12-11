"""Rank mouse 3T3-L1 GEO RNA-seq samples quantified uniformly by ARCHS4."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from extend_muscle import HERE, series


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    data = p.parse_args().data
    studies = ['GSE95533', 'GSE174132', 'GSE239950']
    patterns = [r'RNA_D([012])_Exp([12])', r'RNAseq_Day(0|1minus|2minus)_rep([12])',
                r'L\d+_Day ([012]) DMSO rep ([123])']
    zips = ['archs4_gse95533_gse174132_12samples.zip', 'archs4_gse239950_9samples.zip']
    matrices = []
    for name in zips:
        with zipfile.ZipFile(data / name) as z:
            assert z.testzip() is None and z.namelist() == ['matrix.tsv']
            matrices.append(pd.read_csv(z.open('matrix.tsv'), sep='\t', index_col=0, keep_default_na=False))
    assert matrices[0].index.equals(matrices[1].index)
    expr = pd.concat(matrices, axis=1)
    assert expr.columns.is_unique and expr.shape[1] == 21 and (expr >= 0).all().all()
    # The service returns uppercase symbols. Exclude rows with collisions in that namespace.
    expr = expr.loc[~expr.index.duplicated(keep=False) & (expr.index != '')].sort_index()
    genes = expr.index.to_numpy(dtype=str)
    rep = np.full((3, 3, 3, len(genes)), np.nan, np.float32)
    rids = np.full(rep.shape[:-1], '', dtype='<U32')
    records = []
    inputs = list(zips)
    for i, (study, pat) in enumerate(zip(studies, patterns)):
        fn = study + '_series_matrix.txt.gz'
        inputs.append(fn)
        meta, _ = series(data / fn)
        for k, (gsm, title) in enumerate(zip(meta['!Sample_geo_accession'][0], meta['!Sample_title'][0])):
            match = re.fullmatch(pat, title)
            if not match:
                continue
            day, source_rep = int(match[1][0]), int(match[2])
            assert meta['!Sample_library_strategy'][0][k] == 'RNA-Seq'
            assert gsm in expr and not rids[i, day, source_rep-1]
            if study == 'GSE174132':
                assert any(row[k] == 'treatment: untreated' for row in meta['!Sample_characteristics_ch1'])
            values = expr[gsm].to_numpy()
            rep[i, day, source_rep-1] = (rankdata(values) - .5) / len(genes)
            rids[i, day, source_rep-1] = gsm
            records.append(dict(study=study, time_h=day*24, within_time_index=source_rep-1, gsm=gsm,
                                title=title, paired_across_times=False, library_counts_all_rows=int(matrices[i//2][gsm].sum())))
    manifest = pd.DataFrame(records).sort_values(['study','time_h','within_time_index'])
    assert set(manifest.gsm) == set(expr) and len(manifest) == 21
    assert (np.sum(rids != '', axis=2) == np.array([[2,2,2],[2,2,2],[3,3,3]])).all()
    out = data / 'mouse_adipose_3study_0_24_48_rank.npz'
    np.savez_compressed(out, x=np.nanmean(rep, axis=2), rep=rep, genes=genes, times=np.array([0,24,48]),
                        groups=np.array(studies), ids=np.array([s+'_study_trajectory' for s in studies]), replicate_ids=rids)
    with np.load(out) as check:
        assert np.array_equal(np.nanmean(check['rep'], axis=2),check['x'])
        assert np.array_equal(np.isfinite(check['rep']).all(axis=-1), rids!='')
    manifest.to_csv(HERE / 'mouse_adipose_samples.tsv', sep='\t', index=False)
    report = dict(file=out.name, genes=len(genes), source_rows=len(matrices[0]), shape=list(rep.shape),
                  selected_GSMs=21, sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                  inputs=[json.loads((data/(n+'.receipt.json')).read_text()) for n in inputs],
                  archs4_endpoint='https://maayanlab.cloud/sigpy/data/samples', species='mouse',
                  archs4_release='Unspecified by SIGPY export. Downloaded bytes fixed by SHA256 and exact GSM queries.')
    (HERE / 'mouse_adipose_manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(out,rep.shape,report['sha256'])


if __name__ == '__main__':
    main()
