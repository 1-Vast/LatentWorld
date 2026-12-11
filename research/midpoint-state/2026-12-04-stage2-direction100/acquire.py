"""Fetch the official study tables on the research host and record byte provenance."""
from pathlib import Path
import concurrent.futures, gzip, hashlib, json, os, re, zipfile
import requests
from openpyxl import load_workbook
import pandas as pd

raw=Path('raw');raw.mkdir(exist_ok=True)
stem='41598_2022_9319_MOESM'
geo='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166425/suppl/GSE166425_countTable.csv.gz'
soft='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166425/soft/GSE166425_family.soft.gz'
host='https://static-content.springer-cdn.net/esm/art%3A10.1038%2Fs41598-022-09319-1/MediaObjects/'
names={geo.split('/')[-1]:[geo],soft.split('/')[-1]:[soft]}
for idx,ext in [(6,'xlsx'),(7,'xlsx'),(8,'xlsx'),(9,'csv')]:
    name=f'{stem}{idx}_ESM.{ext}'
    names[name]=[host+name,host.replace('springer-cdn.net','springer.com')+name,
        'https://www.ebi.ac.uk/biostudies/files/S-EPMC8971507/'+name]
def get(item):
    name,urls=item;p=raw/name
    for url in urls:
        try:
            z=requests.get(url,timeout=(10,50));z.raise_for_status();body=z.content
            if name.endswith('.xlsx'):assert body.startswith(b'PK')
            elif name.endswith('.gz'):gzip.decompress(body)
            else:assert b'<html' not in body[:500].lower() and len(body)>1000
            p.write_bytes(body); print(name,len(body),flush=True)
            return dict(file=name,source=url,sha256=hashlib.sha256(body).hexdigest(),size=len(body))
        except Exception as e:print(name,str(e)[:140],flush=True)
    raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(6) as ex:files=list(ex.map(get,names.items()))
Path('sources.json').write_text(json.dumps(files,indent=2))
for p in sorted(raw.glob('*.xlsx')):
    wb=load_workbook(p,read_only=True,data_only=True)
    for w in wb:
        print(p.name,w.title,w.max_row,w.max_column,[str(tuple(row[:12]))[:240] for row in list(__import__('itertools').islice(w.values,3))])
for p in [raw/'GSE166425_countTable.csv.gz',*raw.glob('*.csv')]:
    a=pd.read_csv(p,nrows=1);print(p.name,list(a)[:36])
print([v.strip() for v in gzip.open(raw/'GSE166425_family.soft.gz','rt',encoding='utf8') if v.startswith('!Sample_title')][:32])
