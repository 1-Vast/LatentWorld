"""Fill the gaps in the existing Sanger multipart source without modifying it."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import sys
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen,Request


ORIGINAL=Path('/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/bridge/sanger')
URL='https://trynkalab.cog.sanger.ac.uk/3obj/phase2_data_qced_cells_cellCycleScored.mtx.gz'
ETAG='"f04c72e25cfc8ba666da10a61d31a231-332"'
TOTAL=5211165392
BLOCK=8*1024**2
N=(TOTAL+BLOCK-1)//BLOCK
OUT=Path('incoming/sanger')
MANIFEST=OUT/'parts.json'


def cached(i):
    old=ORIGINAL/'counts.parts'/str(i)
    for file in (old,OUT/str(i)):
        stamp=file.with_suffix('.sha256')
        if file.exists() and stamp.exists():
            if file.stat().st_size!=min(BLOCK,TOTAL-i*BLOCK):
                continue
            value=hashlib.sha256(file.read_bytes()).hexdigest()
            if value==stamp.read_text().strip():
                return file,value
    return None


def piece(i):
    dest=OUT/str(i)
    partial=dest.with_suffix('.part')
    assert not dest.exists()
    start=i*BLOCK
    end=min(start+BLOCK,TOTAL)
    for attempt in range(5):
        now=start+(partial.stat().st_size if partial.exists() else 0)
        assert start<=now<=end
        if now==end:
            break
        headers={'Range':f'bytes={now}-{end-1}','If-Match':ETAG,'Accept-Encoding':'identity'}
        try:
            with urlopen(Request(URL,headers=headers),timeout=120) as r:
                assert r.status==206 and r.headers.get('ETag')==ETAG
                assert r.headers.get('Content-Range')==f'bytes {now}-{end-1}/{TOTAL}'
                assert int(r.headers['Content-Length'])==end-now
                assert r.headers.get('Content-Encoding','identity')=='identity'
                with partial.open('ab') as f:
                    while now<end:
                        data=r.read(min(65536,end-now))
                        if not data:
                            raise IOError('short read')
                        f.write(data)
                        now+=len(data)
            break
        except HTTPError as e:
            if e.code not in (429,500,502,503,504):
                raise
            sleep(max(15,int(e.headers.get('Retry-After',0))))
        except (TimeoutError,OSError,IncompleteRead):
            sleep(2**attempt)
    assert partial.stat().st_size==end-start
    h=hashlib.sha256(partial.read_bytes()).hexdigest()
    partial.rename(dest)
    dest.with_suffix('.sha256').write_text(h)
    assert cached(i)==(dest,h)
    return i


def record(stream=False):
    parts=[]
    digest=hashlib.sha256()
    for i in range(N):
        file,expected=cached(i)
        data=file.read_bytes()
        assert hashlib.sha256(data).hexdigest()==expected
        digest.update(data)
        parts.append([i,str(file),len(data),expected])
        if stream:
            sys.stdout.buffer.write(data)
    meta=dict(bytes=sum(v[2] for v in parts),etag=ETAG,sha256=digest.hexdigest(),url=URL,parts=parts)
    assert meta['bytes']==TOTAL
    if stream:
        assert meta==json.loads(MANIFEST.read_text())
    else:
        MANIFEST.write_text(json.dumps(meta,sort_keys=True)+'\n')
        print('closed',digest.hexdigest(),flush=True)


def fetch():
    with urlopen(Request(URL,method='HEAD'),timeout=60) as h:
        assert int(h.headers['Content-Length'])==TOTAL and h.headers['ETag']==ETAG
    missing=[i for i in range(N) if cached(i) is None]
    print('missing',len(missing),'remaining bytes',sum(min(BLOCK,TOTAL-i*BLOCK) for i in missing),flush=True)
    failed=[]
    with ThreadPoolExecutor(max_workers=8) as executor:
        jobs={executor.submit(piece,i):i for i in missing}
        for j,f in enumerate(as_completed(jobs),1):
            try:
                f.result()
            except Exception as e:
                print('failed',jobs[f],type(e).__name__,str(e)[:110],flush=True)
                failed.append(jobs[f])
                if len(failed)>=4:
                    for work in jobs:
                        work.cancel()
                    raise
            if j%8==0:
                print('completed',j,len(missing),'failures',len(failed),flush=True)
    assert not failed
    record()


if __name__=='__main__':
    if sys.argv[1]=='stream':
        record(True)
    else:
        assert sys.argv[1]=='fetch'
        OUT.mkdir(exist_ok=True)
        with (OUT/'acquire.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fetch()
