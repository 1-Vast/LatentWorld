"""Independent recount and origin expression replay from source with a direct row join."""
import hashlib
import json

import h5py
import numpy as np
import pandas as pd

from http_h5 import ByteFile
from prepare import column


def verify():
    data=np.load('clades.npz',allow_pickle=False)
    mask=data['observed_gene_mask']
    assert np.array_equal(data['x_2048'][:,mask],data['x']) and (data['x_2048'][:,~mask]==0).all()
    with h5py.File(ByteFile(),'r') as h:
        obs=h['obs']; row_id=column(obs,'_index')
        assert len(set(row_id))==len(row_id)
        df=pd.DataFrame({k:column(obs,k) for k in ['clones','Timepoint','def_lab','GFP']},index=row_id)
        df=df[df.GFP.eq('GFP+') & df.clones.str.fullmatch(r'Clone_\s*\d+')]
        visits=['Day3','Day10','Day17']; active=set.intersection(*(set(df.loc[df.Timepoint.eq(t),'clones']) for t in visits))
        assert active==set(data['unit'])
        stat=df.groupby(['clones','Timepoint','def_lab']).size().to_dict()
        for i,cl in enumerate(data['unit']):
            arr=np.array([[stat.get((cl,t,k),0) for k in data['labels']] for t in visits]); assert np.array_equal(arr,data['n'][i])
        raw=h['raw/X']; gem=column(h['raw/var'],'Gene'); lookup=pd.Index(gem).get_indexer(data['genes']); assert min(lookup)>=0
        ind=raw['indptr'][:]; maxima=0.; mr=0.; nrow=0
        for i,cl in enumerate(data['unit']):
            barcodes=df.index[df.Timepoint.eq('Day3') & df.clones.eq(cl)]; ix=pd.Index(row_id).get_indexer(barcodes)
            v=np.zeros((len(ix),len(gem)))
            for j,k in enumerate(ix):
                lb,rb=ind[k:k+2]; v[j,raw['indices'][lb:rb]]=raw['data'][lb:rb];nrow+=1
            mr=max(mr,float(abs(np.expm1(v).sum(1)/1e4-1).max()))
            maxima=max(maxima,float(abs(v.mean(0)[lookup]-data['x'][i]).max()))
        assert mr<.005 and maxima<5e-7
    sha=hashlib.sha256(open('clades.npz','rb').read()).hexdigest()
    result=dict(sha256=sha,unique_source_rows=len(row_id),counts_checked=int(data['n'].size),counts_max_difference=0,
                origin_rows_recovered=nrow,rna_values_checked=int(data['x'].size),max_rna_abs_difference=maxima,
                max_relative_deviation_recovered_per_cell_cp10k=mr,
                files=['clades.npz','clades-counts.npz','counts.json','audit.json'])
    open('verification.json','w').write(json.dumps(result,indent=2));print(result)


if __name__=='__main__': verify()
