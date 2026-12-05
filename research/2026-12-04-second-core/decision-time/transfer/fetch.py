"""Fetch and verify the published supplement; range requests stay on the research server."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from xml.etree import ElementTree as ET
from hashlib import md5
import json

base='https://pmc-oa-opendata.s3.amazonaws.com/'
keep={'4_ESM.xlsx','7_ESM.csv','9_ESM.csv','12_ESM.xlsx','15_ESM.xlsx'}
def chunk(item):
    key,start,end=item
    for attempt in range(4):
        try:
            req=Request(base+key,headers={'Range':f'bytes={start}-{end}'})
            with urlopen(req,timeout=30) as res:data=res.read()
            assert len(data)==end-start+1
            return data
        except Exception:
            if attempt==3:raise

def fetch():
    out={}
    for row in ET.parse('files.xml').getroot():
        if not row.tag.endswith('Contents'):continue
        meta={v.tag.split('}')[-1]:v.text for v in row}
        key=meta['Key'];f=key.split('MOESM')[-1]
        if f not in keep:continue
        n=int(meta['Size']);expected=meta['ETag'].strip('"')
        target=Path('source-'+f)
        old=Path(f)
        if old.exists() and old.stat().st_size==n:
            data=old.read_bytes()
        else:
            block=160000
            with ThreadPoolExecutor(max_workers=18) as pool:
                data=b''.join(pool.map(chunk,[(key,i,min(i+block,n)-1) for i in range(0,n,block)]))
        digest=md5(data).hexdigest()
        etag=digest
        if '-' in expected:
            parts=[md5(data[j:j+8388608]).digest() for j in range(0,len(data),8388608)]
            etag=md5(b''.join(parts)).hexdigest()+'-'+str(len(parts))
        assert len(data)==n and etag==expected
        target.write_bytes(data);out[f]={'bytes':n,'md5':digest,'published_etag':expected}
    Path('input-files.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':fetch()

