"""Build study-level C2C12 0/24/48 h rank panel from authorized GEO files.

Run: python build_panel.py --root D:/cell/remote/lcw_reliability10_20261203/muscle
Replicate indices are within time only; they do not imply matched wells.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


def series(path):
    meta = {}
    table = []
    active = False
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('!series_matrix_table_end'):
                break
            if active:
                table.append(line)
            elif line.startswith('!series_matrix_table_begin'):
                active = True
            elif line.startswith('!'):
                row = next(csv.reader([line], delimiter='\t'))
                meta.setdefault(row[0], []).append(row[1:])
    frame = pd.read_csv(io.StringIO(''.join(table)), sep='\t', index_col=0) if len(table) > 1 else None
    return meta, frame


def mapping(root, platform):
    path = root / (platform + '.soft')
    lines = path.read_text(encoding='utf-8').splitlines()
    begin = lines.index('!platform_table_begin') + 1
    end = lines.index('!platform_table_end')
    df = pd.read_csv(io.StringIO('\n'.join(lines[begin:end])), sep='\t', dtype=str, keep_default_na=False)
    col = 'Gene Symbol' if platform == 'GPL1261' else 'Symbol'
    out = df[['ID', col]].rename(columns={'ID': 'feature_id', col: 'gene'})
    out['accepted'] = out.gene.str.match(r'^[A-Za-z0-9_.-]+$') & ~out.gene.isin(['', '---', 'NA'])
    out.to_csv(root / (platform + '_probe_to_gene.tsv.gz'), sep='\t', index=False)
    return dict(zip(out.loc[out.accepted, 'feature_id'], out.loc[out.accepted, 'gene']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    maps = {g: mapping(root, g) for g in ['GPL1261', 'GPL6887']}
    datasets = {}
    records = []
    provenance = []
    sample_ids = {}
    for acc in ['GSE11415', 'GSE16992', 'GSE20059', 'GSE224489', 'GSE294800']:
        meta, values = series(root / (acc + '_series_matrix.txt.gz'))
        titles = meta['!Sample_title'][0]
        gsms = meta['!Sample_geo_accession'][0]
        provenance.append({
            'accession': acc, 'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=' + acc,
            'title': meta.get('!Series_title'), 'publication': meta.get('!Series_pubmed_id'),
            'contact': meta.get('!Series_contact_name'), 'institution': meta.get('!Series_contact_institute'),
            'overall_design': meta.get('!Series_overall_design'),
            'growth_protocol': meta.get('!Sample_growth_protocol_ch1'),
            'treatment_protocol': meta.get('!Sample_treatment_protocol_ch1'),
            'data_processing': meta.get('!Sample_data_processing'),
        })
        if acc == 'GSE11415':
            selected = {0: list(range(3, 6)), 24: list(range(9, 12)), 48: list(range(12, 15)), 72: list(range(15, 18))}
        elif acc == 'GSE16992':
            selected = {0: list(range(3, 6)), 24: list(range(30, 33)), 48: list(range(33, 36))}
        elif acc == 'GSE20059':
            selected = {0: list(range(3, 6)), 24: list(range(6, 9)), 48: list(range(9, 12))}
        else:
            selected = {0: [0, 1, 2], 24: [6, 7, 8], 48: [9, 10, 11]} if acc == 'GSE224489' else {0: [0, 1, 2], 24: [3, 4, 5], 48: [6, 7, 8]}
        if acc in ['GSE11415', 'GSE16992', 'GSE20059']:
            platform = meta['!Sample_platform_id'][0][0]
            values['gene'] = values.index.astype(str).map(maps[platform])
        elif acc == 'GSE224489':
            values = pd.read_csv(root / 'GSE224489_counts.txt.gz', sep='\t', index_col=0)
            features = pd.DataFrame({'feature_id': values.index, 'gene': [s.split('|')[-1] for s in values.index]})
            features.to_csv(root / (acc + '_feature_to_gene.tsv.gz'), sep='\t', index=False)
            values['gene'] = features.gene.to_numpy()
        else:
            values = pd.read_csv(root / 'GSE294800_GE_CPM.txt.gz', sep='\t', index_col=0)
            values['gene'] = values.index.astype(str)
            pd.DataFrame({'feature_id': values.index, 'gene': values.index}).to_csv(root / (acc + '_feature_to_gene.tsv.gz'), sep='\t', index=False)
        # Preserve symbol case. Reject unmapped/ambiguous array features, then median-collapse probes.
        grouped = values.dropna(subset=['gene']).groupby('gene', sort=True).median(numeric_only=True)
        assert grouped.shape[1] >= 12
        datasets[acc] = {}
        sample_ids[acc] = {}
        for time, indices in selected.items():
            datasets[acc][time] = grouped.iloc[:, indices]
            sample_ids[acc][time] = [gsms[i] for i in indices]
            for k, i in enumerate(indices):
                records.append({'study': acc, 'time_h': time, 'within_time_replicate_index': k,
                                'gsm': gsms[i], 'title': titles[i], 'matrix_column': grouped.columns[i],
                                'paired_across_times': False})
    genes = sorted(set.intersection(*(set(next(iter(v.values())).index) for v in datasets.values())))
    assert len(genes) > 1000
    groups = list(datasets)
    def save(name, study_list, times):
        rep = np.full((len(study_list), len(times), 3, len(genes)), np.nan, dtype=np.float32)
        rids = np.full((len(study_list), len(times), 3), '', dtype='<U30')
        for n, study in enumerate(study_list):
            for j, time in enumerate(times):
                frame = datasets[study][time].loc[genes]
                assert frame.shape == (len(genes), 3)
                assert np.isfinite(frame.to_numpy()).all()
                # Every sample is ranked only over exactly the same measured gene universe.
                ranks = (frame.rank(axis=0, method='average') - 0.5) / len(genes)
                rep[n, j] = ranks.to_numpy().T
                rids[n, j] = sample_ids[study][time]
        x = np.nanmean(rep, axis=2)
        assert np.isfinite(x).all() and np.min(rep) >= 0 and np.max(rep) <= 1
        assert len(set(study_list)) == len(study_list)
        np.savez_compressed(root / name, x=x, rep=rep, groups=np.array(study_list),
                            ids=np.array([s + '_study_trajectory' for s in study_list]),
                            genes=np.array(genes), times=np.array(times), replicate_ids=rids)
        return {'file': name, 'x_shape': list(x.shape), 'rep_shape': list(rep.shape), 'groups': study_list, 'times': times}
    outputs = [save('muscle_5study_0_24_48_rank.npz', groups, [0, 24, 48]),
               save('muscle_4study_0_24_48_rank.npz', groups[:4], [0, 24, 48]),
               save('muscle_72h_available_rank.npz', ['GSE11415'], [0, 24, 48, 72])]
    pd.DataFrame(records).to_csv(root / 'selected_samples.tsv', sep='\t', index=False)
    (root / 'study_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    files = []
    for path in root.iterdir():
        if path.is_file() and path.suffix not in ['.py'] and path.name != 'panel_manifest.json':
            files.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    report = {'outputs': outputs, 'n_genes': len(genes), 'sample_count': len(records), 'files': files,
              'excluded_related_series': {'GSE17038': 'Same PMID 22147266 and McGill study as GSE16992; not an independent study'},
              'normalization': 'Median feature collapse by exact case-sensitive GEO gene symbol, shared-gene intersection, per-sample average-tie percentile=(rank-.5)/G, then within-study/time sample mean.',
              'rank_pairing': 'Replicate axis is within-time only. Never interpret same k across times as same well or paired experiment.'}
    (root / 'panel_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['outputs', 'n_genes', 'sample_count']}, indent=2))


if __name__ == '__main__':
    main()
