import collections, csv, gzip, hashlib, io, json, re, sqlite3, zipfile
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path('/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/decision-time/dream.SnryuEO7/raw')
EXPR = ROOT / 'dream.verified.gz'
VOCAB = Path('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz')


def read_gold():
    table = openpyxl.load_workbook('primary16.xlsx', read_only=True, data_only=True).active
    xlsx = {tuple(sorted(row[:2])): row[2:] for row in list(table.values)[1:]}
    with zipfile.ZipFile('primary17.zip') as archive:
        name = next(f for f in archive.namelist() if f.endswith('drug_synergy_data_IC20.txt'))
        rows = list(csv.reader(io.StringIO(archive.read(name).decode()), delimiter='\t'))
    tsv = {tuple(sorted(row[:2])): list(map(float, row[2:4])) for row in rows[1:] if row}
    assert xlsx.keys() == tsv.keys() and len(tsv) == 91
    error = np.max([np.max(np.abs(np.array(xlsx[k])-tsv[k])) for k in tsv])
    assert error < 1e-6, error
    names = sorted({s for k in tsv for s in k})
    y, sem = np.full((2, len(names), len(names)), np.nan)
    for (a,b), (v,s) in xlsx.items():
        i, j = names.index(a), names.index(b)
        y[i,j] = y[j,i] = v
        sem[i,j] = sem[j,i] = s
    return names, y, sem, error


def gene_axis():
    ref = np.load(VOCAB, allow_pickle=True)['symbols'].astype(str)
    assert len(ref) == len(set(ref)) == 2048
    with open('symbol-entrez.tsv') as handle:
        x = list(csv.DictReader(handle, delimiter='\t'))
    symbols = {r['NCBI Gene ID']: r['Approved symbol'] for r in x if r['NCBI Gene ID']}
    db = sqlite3.connect('hgu219.db/inst/extdata/hgu219.sqlite')
    official = set(ref)
    mapping = {p:symbols[str(e)] for p,e in db.execute('select probe_id, gene_id from probes where is_multiple = 0')
               if symbols.get(str(e)) in official}
    return ref, mapping


def parse():
    official, probe = gene_axis()
    meta = collections.defaultdict(list)
    values = collections.defaultdict(list)
    with gzip.open(EXPR,'rt') as f:
        for row in csv.reader(f, delimiter='\t'):
            if not row:
                continue
            if row[0].startswith('!Sample_'):
                meta[row[0]].append(row[1:])
            elif row[0] in probe:
                values[probe[row[0]]].append(np.array(row[1:], dtype=np.float64))
    genes = np.array([g for g in official if g in values])
    x = np.stack([np.mean(values[g], axis=0) for g in genes],axis=1)
    assert np.isfinite(x).all()
    chips = []
    for gsm, title, fields in zip(meta['!Sample_geo_accession'][0],meta['!Sample_title'][0],zip(*meta['!Sample_characteristics_ch1'])):
        info = dict(v.split(': ',1) for v in fields if ': ' in v)
        name = {'Doxorubicin hydrochloride':'Doxorubicin','H-7, Dihydrochloride':'H-7'}.get(info.get('drug'), info.get('drug'))
        hour = re.findall(r'\d+',info.get('time point',''))
        dose = re.findall(r'[\d.]+',info.get('concentration',''))
        chips.append(dict(gsm=gsm,title=title,name=name, hour=int(hour[0]) if hour else None, dose=float(dose[0]) if dose else None))
    return genes, x, chips, sum(map(len,values.values()))


def main():
    names,y,sem,gold_diff = read_gold()
    genes,x,chips,p = parse()
    groups=collections.defaultdict(list)
    for i,c in enumerate(chips):
        groups[c['name'], c['hour'], c['dose']].append(i)
    records, arrays = {}, {}
    control = []
    for t in (6,12,24):
        idx = [i for i,c in enumerate(chips) if c['name']=='DMSO' and c['hour']==t]
        assert len(idx)>1, (t,groups.keys())
        control.append(x[idx].mean(axis=0))
    for name in names:
        details = [[(dose,ids) for (n,h,dose),ids in groups.items() if n==name and h==t] for t in (6,12,24)]
        if not all(details):
            raise RuntimeError((name,sorted(set(c['name'] or '?' for c in chips))))
        low, avg, dossier = [], [], []
        for tt, d in enumerate(details):
            d.sort()
            low.append(x[d[0][1]].mean(axis=0)-control[tt])
            avg.append(np.mean([x[ids].mean(axis=0) for _,ids in d],axis=0)-control[tt])
            dossier.append({dose:[chips[i]['gsm'] for i in ids] for dose,ids in d})
        lows = np.array([d[0][0] for d in details])
        assert lows.max() <= 1.01*lows.min(), (name,lows)
        arrays[name]=(low,avg)
        records[name]=dossier
    paths = {k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in [str(EXPR),str(VOCAB),'primary16.xlsx','primary17.zip','hgu219.db.tar.gz','symbol-entrez.tsv']}
    np.savez_compressed('expression-gold.npz',low=np.array([arrays[n][0] for n in names]),averaged=np.array([arrays[n][1] for n in names]),names=names,genes=genes,y=y,sem=sem)
    audit=dict(gold_pairs=int(np.triu(np.isfinite(y),1).sum()),gold_copy_max_abs=float(gold_diff),chips=len(chips),mapped_symbols=len(genes),mapped_probes=p,ids=records,controls={t:[c['gsm'] for c in chips if c['name']=='DMSO' and c['hour']==t] for t in (6,12,24)},sources_sha256=paths)
    Path('prepare.json').write_text(json.dumps(audit,indent=2))
    print({k:audit[k] for k in ['gold_pairs','gold_copy_max_abs','chips','mapped_symbols','mapped_probes']})
    for name,v in records.items():
        print(name,[[[k,len(ids)] for k,ids in b.items()] for b in v])


if __name__ == '__main__':
    main()

