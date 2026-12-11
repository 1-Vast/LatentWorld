"""Decode the 29 GSE117123 bulk RNA libraries and their actual weekly intervention schedules."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
import pandas as pd


BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117123/'
FILES = {
    'counts': ('suppl/GSE117123_complete_unnormalized_counts.txt.gz',
               'd9de3f9f8615bf0a2acad79b52c8293c01cf17f6591d1afbe42f806860eea805'),
    'metadata': ('matrix/GSE117123_series_matrix.txt.gz',
                 '8ce93f9f9f5a966c550b9b8ab8accb89bda8247a611c4a18f7e638e6686d8e17'),
}
CONDITION = {
    'Vector': ('vector', 'empty_vector', 0, ()),
    'V600E': ('baseline', 'induced_no_drug', 0, ()),
    'V600E_LGX': ('acute', 'acute', 20, ()),
    'Week_1': ('W1', 'shared', 168, (1,)),
    'Week_2_continuous': ('C2', 'continuous', 336, (1,1)),
    'Week_2_Intermittent_DrugOff': ('I2', 'intermittent', 336, (1,0)),
    'Week_3_continuous': ('C3', 'continuous', 504, (1,1,1)),
    'Week_3_Intermittent_DrugOn': ('I3', 'intermittent', 504, (1,0,1)),
    'Week_4_continuous': ('C4', 'continuous', 672, (1,1,1,1)),
    'Week_4_Intermittent_DrugOff': ('I4', 'intermittent', 672, (1,0,1,0)),
}


def source_file(raw, kind):
    suffix, checksum = FILES[kind]
    path = raw / Path(suffix).name
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(BASE+suffix, timeout=90) as response:
            blob = response.read()
    if sha256(blob).hexdigest()!=checksum:
        raise ValueError(f'Raw {kind} differs from the checked GEO file: {path}')
    if not path.exists():
        path.write_bytes(blob)
    return path


def characteristics(rows, prefix):
    hits=[line for line in rows['!Sample_characteristics_ch1'] if all(v.startswith(prefix) for v in line)]
    assert len(hits)==1
    return [v[len(prefix):] for v in hits[0]]


def sample_records(metadata, expression_columns):
    rows=defaultdict(list)
    with gzip.open(metadata, 'rt', encoding='utf-8') as handle:
        for line in csv.reader(handle, delimiter='\t'):
            if line and line[0].startswith('!Sample_'):
                rows[line[0]].append(line[1:])
    gsm,=rows['!Sample_geo_accession']; titles,=rows['!Sample_title']
    treatments=characteristics(rows,'drug treatment: '); cell_lines=characteristics(rows,'cell line: ')
    assert len(gsm)==len(set(gsm))==len(set(titles))==29 and set(gsm)=={f'GSM{i}' for i in range(3271560,3271589)}
    result=[]; schedules=[]
    for g,title,drugs,line in zip(gsm,titles,treatments,cell_lines,strict=True):
        name,number=title.rsplit('_rep_',1); rep=int(number)
        condition,phase,hours,schedule=CONDITION[name]
        column=title
        if condition=='I3':
            assert g==f'GSM{3271580+rep}' and title not in expression_columns
            column=title.replace('DrugOn', 'DrugOff')
        assert column in expression_columns and rep in (1,2,3)
        assert line==('WM239A' if condition=='vector' else 'WM239A overexpressing BRAF-V600E')
        if not schedule:
            assert drugs==('500nM LGX818 for 20hr' if condition=='acute' else 'None')
        else:
            # Audit each action against the GSM treatment record, independent of the sample title.
            exposure=[]
            for molecule,duration in re.findall(r'(500nM LGX818|DMSO) for (\d+)d',drugs):
                assert int(duration)%7==0
                exposure.extend([int(molecule!='DMSO')]*(int(duration)//7))
            assert tuple(exposure)==schedule and len(schedule)*168==hours
        schedules.append(list(schedule)+[-1]*(4-len(schedule)))
        result.append(dict(gsm=g,title=title,count_column=column,rep=rep,condition=condition,phase=phase,
                           elapsed_hours=hours,day=hours/24,schedule=''.join(map(str,schedule)),
                           cell_line=line,drug_treatment=drugs,corrected_count_label=column!=title))
    assert {r['count_column'] for r in result}==set(expression_columns) and len(expression_columns)==29
    m=pd.DataFrame(result)
    assert m.groupby('condition').size().to_dict()=={v[0]:2 if v[0]=='C4' else 3 for v in CONDITION.values()}
    assert set(m.loc[m.condition=='C4','rep'])=={1,2}
    return m,np.asarray(schedules,dtype=np.int8)


def main(args):
    if args.counts is not None or args.matrix is not None:
        if args.counts is None or args.matrix is None:
            raise ValueError('--counts and --matrix must be supplied together')
        files={'counts':args.counts,'metadata':args.matrix}
        for key,p in files.items():
            if sha256(p.read_bytes()).hexdigest()!=FILES[key][1]:
                raise ValueError(f'Provided file differs from the audited GEO {key} file: {p}')
    else:
        if args.raw is None:
            raise ValueError('Supply --counts and --matrix, or select a download cache using --raw')
        args.raw.mkdir(parents=True,exist_ok=True)
        files={k:source_file(args.raw,k) for k in FILES}
    if args.out.suffix.lower()=='.npz':
        output=args.out; samples=output.with_suffix('.samples.tsv'); source=output.with_suffix('.source.json')
    else:
        output=args.out/'weekly.npz';samples=args.out/'samples.tsv';source=args.out/'source.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(files['counts'],sep='\t',keep_default_na=False)
    assert list(raw.columns[:3])==['Ensembl.gene.ID','symbol','name']
    meta,schedule=sample_records(files['metadata'],list(raw.columns[3:]))
    ids=raw.iloc[:,0].to_numpy(str);symbols=raw.symbol.to_numpy(str)
    assert len(set(ids))==len(ids)==60675 and all(re.fullmatch(r'ENSG\d+',s) for s in ids)
    counts=raw[meta.count_column].to_numpy().T
    assert counts.dtype.kind in 'iu' and counts.min()>=0 and counts.max()<=np.iinfo(np.int32).max
    counts=counts.astype(np.int32);depth=counts.sum(axis=1,dtype=np.int64);assert (depth>0).all()
    archive=dict(counts=counts, log_cpm=np.log1p(counts*(1e6/depth[:,None])), library_size=depth,
                 gene_id=ids,gene_symbol=symbols,weekly_actions=schedule)
    for name in meta:
        archive[name]=meta[name].to_numpy(str) if meta[name].dtype.kind=='O' else meta[name].to_numpy()
    receipt=dict(study='GSE117123',paper='https://pmc.ncbi.nlm.nih.gov/articles/PMC8944661/',
                 sources={k:dict(url=BASE+url,sha256=digest,bytes=files[k].stat().st_size) for k,(url,digest) in FILES.items()},
                 samples=len(meta),features=len(ids),repeated_nonempty_gene_symbols=int(sum(n>1 for s,n in raw.symbol.value_counts().items() if s)),
                 corrections=meta[meta.corrected_count_label][['gsm','count_column','title','drug_treatment']].to_dict('records'),
                 unit='Bulk RNA library. Replicate numbers are within-condition author labels. Cross-time culture pairing is undocumented.',
                 controls='Empty vector and induced BRAF V600E show drug treatment None in GEO. RNA-seq follows 72 h induction. Acute is a separate 20 h exposure. Intermittent OFF weeks explicitly receive DMSO.',
                 schedule='One element per full week after induced baseline: -1 not reached, 0 DMSO, 1 500 nM encorafenib. Acute and vector are separate conditions. Day zero is a model reference, not a paired longitudinal observation.',
                 normalization='Natural log1p per million mapped gene counts; all 60,675 gene rows contribute to each library denominator.',
                 phase_counts={str(p):int(n) for p,n in meta.condition.value_counts().items()})
    if args.catalog:
        axis=pd.read_csv(args.catalog,sep='\t',dtype=str,keep_default_na=False)
        assert axis.gene_id.is_unique and axis.gene_id.ne('').all()
        # Exact IDs take precedence. A different ID with the requested symbol stays an explicitly labelled alternative.
        idx=pd.Index(ids).get_indexer(axis.gene_id); symbol_rows=defaultdict(list)
        for i,s in enumerate(symbols):
            if s: symbol_rows[s].append(i)
        by_symbol=np.array([symbol_rows[s][0] if len(symbol_rows[s])==1 else -1 for s in axis.gene_symbol],int)
        archive.update(catalog_gene_id=axis.gene_id.to_numpy(str),catalog_gene_symbol=axis.gene_symbol.to_numpy(str),
                       catalog_id_index=idx,catalog_unique_symbol_index=by_symbol)
        receipt['catalog']=dict(sha256=sha256(args.catalog.read_bytes()).hexdigest(),size=len(idx),exact_id=int((idx>=0).sum()),
                                unique_symbol_only=[dict(catalog_id=axis.gene_id.iloc[i],symbol=axis.gene_symbol.iloc[i],
                                                         author_id=ids[by_symbol[i]]) for i in np.flatnonzero((idx<0)&(by_symbol>=0))])
    np.savez_compressed(output,**archive)
    meta.to_csv(samples,sep='\t',index=False)
    source.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,help='Download/cache the two official .gz files if explicit files are omitted')
    parser.add_argument('--counts',type=Path,help='Official compressed GEO unnormalized counts file')
    parser.add_argument('--matrix',type=Path,help='Official compressed GEO series matrix containing title, GSM, treatment')
    parser.add_argument('--out',required=True,type=Path,help='Output directory or explicit .npz file')
    parser.add_argument('--catalog',type=Path,help='Optional pretraining catalog with gene_id and gene_symbol')
    main(parser.parse_args())
