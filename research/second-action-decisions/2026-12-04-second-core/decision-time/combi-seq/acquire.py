from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib
import gzip
import json
from xml.etree import ElementTree as ET

geo='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE174nnn/GSE174695/suppl/'
url='https://pmc-oa-opendata.s3.amazonaws.com/'
key='PMC9343464.1/41467_2022_32197_MOESM8_ESM.xlsx'

def get(spec):
    link,a,b=spec
    for attempt in range(4):
        try:
            with urlopen(Request(link,headers={'Range':f'bytes={a}-{b}'}),timeout=28) as response:
                data=response.read()
                assert response.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/')
                assert len(data)==b-a+1
            return data
        except Exception:
            if attempt==3:raise

def fetch(link,f,n):
    with ThreadPoolExecutor(max_workers=18) as pool:
        data=b''.join(pool.map(get,[(link,i,min(i+120000,n)-1) for i in range(0,n,120000)]))
    Path(f).write_bytes(data);return data

if __name__=='__main__':
    for row in ET.parse('pmc.xml').getroot().findall('{*}Contents'):
        if row.find('{*}Key').text==key:
            n=int(row.find('{*}Size').text);tag=row.find('{*}ETag').text.strip('"')
    x=fetch(url+key,'source8.xlsx',n);assert hashlib.md5(x).hexdigest()==tag
    u=geo+'GSE174695_large_scale_matrix.csv.gz'
    with urlopen(Request(u,headers={'Range':'bytes=0-0'}),timeout=15) as resp:
        total=int(resp.headers['Content-Range'].split('/')[-1])
    x=fetch(u,'raw-matrix.csv.gz',total);gzip.decompress(x)
    m=Path('meta.csv.gz').read_bytes();gzip.decompress(m)
    Path('source-files.json').write_text(json.dumps({'source8.xlsx':{'bytes':n,'etag':tag},'raw-matrix.csv.gz':{'bytes':len(x),'sha256':hashlib.sha256(x).hexdigest()},'meta.csv.gz':{'bytes':len(m),'sha256':hashlib.sha256(m).hexdigest()}},indent=2))

