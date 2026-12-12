"""Import the three selected GEO processed assets on the training host."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from holdout_registry import BED_WAVES,BED_HOURS,FAST_SERIES,MEALS,parse_fast,parse_meal,parse_bed
from panels import Panel,digest
from sources import sha,write

STUDIES = ('GSE165149','GSE56960','GSE253864')
CHRONIC = 'GSE253864Clock'
PANELS = Path('incoming/panels')


def read(name):
    file, = Path('incoming').glob(name+'*.gz')
    receipt = json.loads(file.with_name(file.name+'.receipt.json').read_text())
    assert receipt['sha256']==sha(file) and file.stat().st_size==receipt['expected_bytes']
    meta = {}
    with gzip.open(file,'rt',encoding='utf-8-sig') as fp:
        if name==STUDIES[0]:
            data = csv.reader(fp)
            header = next(data)
            assert header[0]=='gene_id'
            titles = header[6:]
            tags = [parse_fast(t) for t in titles]
            indices = np.arange(6,len(header))
        else:
            for line in fp:
                if line.startswith('!series_matrix_table_begin'):
                    break
                if line.startswith('!Sample_'):
                    k,*v = next(csv.reader([line],delimiter='\t'))
                    if k in ('!Sample_title','!Sample_geo_accession','!Sample_platform_id',
                             '!Sample_data_processing'):
                        meta[k] = v
            data = csv.reader(fp,delimiter='\t')
            header = next(data)
            assert header[0]=='ID_REF'
            ids = meta['!Sample_geo_accession']
            mapping = {v:i for i,v in enumerate(header)}
            assert len(set(ids))==len(ids) and set(header[1:])==set(ids) and len(header)==len(ids)+1
            titles = meta['!Sample_title']
            assert len(titles)==len(ids)
            indices = np.array([mapping[v] for v in ids])
            parse = parse_meal if name==STUDIES[1] else parse_bed
            tags = [parse(t.strip()) for t in titles]
        labels,rows = [],[]
        for record in data:
            if not record:
                continue
            if record[0]=='!series_matrix_table_end':
                break
            assert len(record)==len(header)
            key = record[0].strip()
            labels.append(key.split('.')[0] if name==STUDIES[0] else key)
            raw = np.asarray(record)[indices]
            try:
                row = raw.astype(float)
            except ValueError:
                row = np.array([float(v) if v.strip().lower() not in ('na','null','nan','') else np.nan
                                for v in raw])
            rows.append(row)
    expected = {STUDIES[0]:(21,63),STUDIES[1]:(14,168),STUDIES[2]:(20,637)}
    observed = (len(set(v[0] for v in tags)),len(tags))
    assert observed==expected[name] and len(set(tags))==len(tags),(observed,Counter(tags).most_common(3))
    label = np.array(labels)
    assert len(np.unique(label))==len(label) and np.all(label!='')
    data = np.asarray(rows).T
    if name==STUDIES[0]:
        assert np.nanmin(data)>=0
        data = np.log1p(data)
    valid = np.flatnonzero(np.isfinite(data).all(0))
    assert len(valid)>=2048
    selected = np.array(sorted(valid,key=lambda i:digest('em12/native/'+label[i]))[:2048])
    folder = PANELS
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(name+'.npz')
    np.savez(path,all_values=data,axes=label,selected=selected,tags=np.array(tags),titles=titles,
             accession=meta.get('!Sample_geo_accession',titles))
    info = dict(source=receipt['final_url'],sha256=receipt['sha256'],bytes=receipt['actual_bytes'],
         transferred=receipt['cumulative_transferred_bytes'],size_verified=receipt['expected_size_verified'],
         source_hash_verified=receipt['source_checksum_verified'],attempts=receipt['attempts_used'],
         completed=receipt['finished_at'],archive=sha(path),unique_ids=len(label),complete_features=len(valid),
         selected=2048,selection_hash=digest('\n'.join(label[selected])),sample_hash=digest('\n'.join(titles)),
         people=observed[0],samples=observed[1],conditions=sorted(set(t[1] for t in tags)),
         platforms=sorted(set(meta.get('!Sample_platform_id',[]))),
         preprocessing=sorted(set(meta.get('!Sample_data_processing',[]))))
    for key in [name]+([CHRONIC] if name==STUDIES[2] else []):
        info[key] = [dict(observed=int(p.observed.sum()),eligible={
               f'{h}x{s}':sum(len(te) for _,_,_,te in p.tasks('transfer',h,s))
               for h,s in [(2,1),(3,1),(4,1),(5,1),(2,2)]}) for p in panels(key)]
    write(Path('evidence')/(name+'_intake.json'),info)
    print(name,observed,len(label),len(valid),info[name],flush=True)


def panels(name,all_features=False):
    key = STUDIES[2] if name==CHRONIC else name
    with np.load(PANELS/(key+'.npz'),allow_pickle=False) as z:
        tags = z['tags']
        idx = slice(None) if all_features else z['selected']
        data = z['all_values'][:,idx]
        genes = z['axes'][idx]
    people = np.unique(tags[:,0])
    order = sorted(people,key=lambda v:digest('em12/'+v))
    split = np.array([str(order.index(v)%4) for v in people])
    series,times = {STUDIES[0]:([FAST_SERIES],[0.,24.,27.]),STUDIES[1]:(MEALS,[0.,2.,4.,6.]),
                    STUDIES[2]:(BED_WAVES,np.arange(6)*4.),
                    CHRONIC:(tuple(map(str,range(len(BED_HOURS)))),np.array([2,10,15,41,68,86])*24.)}[name]
    for cond in series:
        values = np.full((len(people),len(times),len(genes)),np.nan)
        clock = np.full(values.shape[:2],np.nan)
        for j,(person,wave,slot) in enumerate(tags):
            level,k = (slot,BED_WAVES.index(wave)) if name==CHRONIC else (wave,int(slot))
            if level==cond:
                i = np.searchsorted(people,person)
                assert np.isnan(clock[i,k])
                values[i,k],clock[i,k] = data[j],times[k]
        yield Panel(name,genes,values,clock,people,people,people,split)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('name',choices=STUDIES)
    read(ap.parse_args().name)
