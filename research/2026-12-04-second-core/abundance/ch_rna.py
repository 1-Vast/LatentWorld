"""Read only source HDF5 bytes needed for observed starting cells; verify S3 ranges."""
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
import h5py
import numpy as np
import pandas as pd

BASE=Path('/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/clonal')
sys.path.insert(0,str(BASE))
from clonal_fastmeta import Cached
from clonal_metadata import PublicH5

BLOCK=1024*1024
CACHE=Path('ranges')
def fetch(i):
    lo=i*BLOCK;hi=min(lo+BLOCK,PublicH5.size)-1
    p=CACHE/str(i)
    if p.is_file() and p.stat().st_size==hi-lo+1:return
    last=None
    for attempt in range(6):
        try:
            req=Request(PublicH5.url,headers={'Range':f'bytes={lo}-{hi}','If-Match':PublicH5.etag})
            with urlopen(req,timeout=35) as response:
                assert response.status==206 and response.headers['content-range']==f'bytes {lo}-{hi}/{PublicH5.size}'
                assert response.headers['etag']==PublicH5.etag
                data=response.read(hi-lo+2)
            assert len(data)==hi-lo+1
            temp=p.with_suffix('.part');temp.write_bytes(data);temp.replace(p)
            return
        except Exception as exc:last=exc;time.sleep(min(attempt+1,4))
    raise IOError((i,str(last)))


def main():
    CACHE.mkdir(exist_ok=True)
    d=dict(np.load('../ch.npz'));rows=d['origin_rows'];groups=d['origin_group'];voc=pd.read_csv('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv',sep='\t')
    with h5py.File(Cached(),'r') as h:
        x=h['X'];ptr=x['indptr'][:].astype('i8')
        print('pointer ready',len(ptr),flush=True)
        names=h['var/_index'].asstr()[:];idx=pd.Index(names).get_indexer(voc.gene_symbol)
        if (idx>=0).sum()<700:idx=pd.Index(names).get_indexer(voc.gene_id)
        idx=idx[idx>=0];assert len(idx)>700
        order=np.full(len(names),-1);order[idx]=np.arange(len(idx));print('genes',len(idx),flush=True)
        sources={};blocks=set()
        for k in ['data','indices']:
            node=x[k];width=node.chunks[0]
            assert node.compression is None and node.dtype.itemsize==4
            tiles={i for row in rows for i in range(ptr[row]//width,(ptr[row+1]-1)//width+1)}
            for t in tiles:
                f=node.id.get_chunk_info_by_coord((int(t*width),))
                sources[(k,t)]=(f.byte_offset,f.size,width,node.dtype.str)
                blocks.update(range(f.byte_offset//BLOCK,(f.byte_offset+f.size-1)//BLOCK+1))
    print('download megabyte blocks',len(blocks),flush=True)
    with ThreadPoolExecutor(8) as ex:
        for _ in ex.map(fetch,sorted(blocks)):pass
    raw={}
    from functools import lru_cache
    @lru_cache(maxsize=16)
    def read(i):return (CACHE/str(i)).read_bytes()
    for (k,t),(low,n,width,dtype) in sources.items():
        start=low//BLOCK
        concat=b''.join(read(i) for i in range(start,(low+n-1)//BLOCK+1))
        raw[k,t]=np.frombuffer(concat[low%BLOCK:low%BLOCK+n],dtype=dtype)
    def slice_(k,lo,hi):
        a=lo//width
        if a==(hi-1)//width:return raw[k,a][lo%width:(hi-1)%width+1]
        return np.concatenate([raw[k,t] for t in range(a,(hi-1)//width+1)])[lo%width:lo%width+hi-lo]
    bags=np.zeros((len(d['unit']),len(idx)),np.float64);maxround=0
    for row,g in zip(rows,groups):
        lo,hi=ptr[row:row+2];v=slice_('data',lo,hi).astype('float64');j=slice_('indices',lo,hi)
        maxround=max(maxround,np.max(abs(v-v.round())));assert v.min()>=0 and v.sum()>0
        mapped=order[j];ok=mapped>=0
        bags[g,mapped[ok]]+=np.log1p(v[ok]*1e4/v.sum())
    assert maxround<1e-5,maxround
    d['x']=(bags/d['c'][:,0,None]).astype('float32')
    np.savez_compressed('../ch-rna.npz',**d)
    Path('../ch-rna-metadata.json').write_text(json.dumps(dict(genes=len(idx),cells=len(rows),families=len(bags),blocks=len(blocks),max_raw_rounding_error=float(maxround),etag=PublicH5.etag),indent=2))
    print('complete',d['x'].shape,flush=True)


if __name__=='__main__':main()
