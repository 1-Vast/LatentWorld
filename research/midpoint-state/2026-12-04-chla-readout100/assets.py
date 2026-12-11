"""Acquire public figure/assay files and inspect their measurement level on the research host."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree as E
import hashlib,json,re,requests
raw=Path('raw');raw.mkdir(exist_ok=True)
def fetch(entry):
    name,urls,kind=entry;p=raw/name
    for url in urls:
        try:
            r=requests.get(url,timeout=(10,40));r.raise_for_status();b=r.content
            if kind=='pdf':assert b.startswith(b'%PDF')
            if kind=='gz':assert b.startswith(b'\x1f\x8b')
            if kind=='xlsx':assert b.startswith(b'PK')
            if kind=='xml':E.fromstring(b)
            p.write_bytes(b);return dict(path=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
        except Exception as e:print(name,str(e)[:160],flush=True)
    return dict(path=name,failed=True)
def suppurl(p):
    return ['https://www.ebi.ac.uk/biostudies/files/S-EPMC9746806/'+p,'https://pmc.ncbi.nlm.nih.gov/articles/instance/9746806/bin/'+p]
entries=[('pdo.pdf',['https://insight.jci.org/articles/view/158060/pdf','https://df6sxcketz7bb.cloudfront.net/manuscripts/158000/158060/jci.insight.158060.v1.pdf','https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9746806/fullTextPDF'],'pdf')]
for n in ['066','067']:
 p='jciinsight-7-158060-s'+n+'.xlsx';entries.append((p,suppurl(p),'xlsx'))
for acc in ['GSE212014','GSE255958','GSE325674']:
 entries.append((acc+'.soft.gz',[f'https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/soft/{acc}_family.soft.gz'],'gz'))
entries.append(('pdo_counts.gz',['https://ftp.ncbi.nlm.nih.gov/geo/series/GSE212nnn/GSE212014/suppl/GSE212014_counts.txt.gz'],'gz'))
with ThreadPoolExecutor(8) as ex:files=list(ex.map(fetch,entries))
Path('assets.json').write_text(json.dumps(files,indent=2))

