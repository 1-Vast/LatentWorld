"""Reconstruct families from the start alone; count every later tagged cell, including zero."""
from pathlib import Path
import hashlib
import json
import re
import sys
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

CTL=Path('/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/clades')
BID=Path('/root/autodl-tmp/lcw_nested_lineage.ON2f0ui3')
CH=Path('/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/clonal')
VOC=pd.read_csv('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv',sep='\t')


def write(name,frame,x,unit,block,days,info):
    keys=np.asarray(sorted(frame.loc[frame.d==0,'unit'].unique()),str)
    counts=pd.crosstab(frame.unit,frame.d).reindex(index=keys,columns=[0,1,2],fill_value=0).to_numpy()
    starts=frame[frame.d==0].copy()
    ix=pd.Index(keys).get_indexer(starts.unit)
    if x is not None:
        array=np.zeros((len(keys),x.shape[1]),np.float32)
        np.add.at(array,ix,x); array/=counts[:,0,None]
    else:
        array=np.zeros((len(keys),0))
    meta=starts.drop_duplicates('unit').set_index('unit').loc[keys]
    a=dict(c=counts,x=array,unit=keys,block=meta[block].to_numpy(dtype=str),cond=meta[unit].to_numpy(dtype=str),
           days=np.stack(meta[days]),origin_rows=starts['row'].to_numpy(),origin_group=ix)
    assert np.all(counts[:,0]>0)
    np.savez_compressed(name+'.npz',**a)
    info.update(families=len(keys),observed_by_day=counts.sum(0).tolist(),zeros_by_future=(counts[:,1:]==0).sum(0).tolist(),
                zero_both=int((counts[:,1:]==0).all(1).sum()),full=int((counts[:,1:]>0).all(1).sum()),
                representation=x.shape[1] if x is not None else 0,blocks=meta[block].value_counts().to_dict())
    Path(name+'-metadata.json').write_text(json.dumps(info,indent=2))
    print(name,info,flush=True)


def fixed_frame(ids,times,constants):
    f=pd.DataFrame(dict(unit=ids,day=times,row=np.arange(len(ids))))
    f=f[f.day.isin(constants)].copy();f['d']=f.day.map(dict(zip(constants,range(3))))
    f['cond']='one';f['block']=f.unit;f['days']=[constants]*len(f)
    return f


def biddy():
    sys.path.insert(0,str(BID))
    from structure import read
    df,x,genes=read()
    f=fixed_frame(df.parent,df.day,[9,15,28])
    f=f[~f.unit.isin(['','NA','nan'])]
    origins=f.loc[f.d==0,'row'].to_numpy()
    # Stored X is already library-normalized (verified separately). Use natural input scale.
    g=pd.Index(np.char.upper(genes)); selected=g.isin(VOC.gene_symbol.str.upper())&~g.duplicated(keep=False)
    xx=x[origins][:,selected].toarray().astype('float64'); xx=np.log1p(xx)
    write('biddy',f,xx,'cond','block','days',dict(source=str(BID),dates=[9,15,28],raw_matrix_value_max=float(x.max()),
          annotation='published Day0 cell-tag family, all Day9 families; no Day3 childern label required',
          expression='log1p author X on unique common symbols'))


def clades():
    sys.path.insert(0,str(CTL))
    from prepare import column
    from http_h5 import ByteFile
    with h5py.File(ByteFile(),'r') as h:
        o=h['obs'];ids=column(o,'clones');ti=column(o,'Timepoint')
        f=fixed_frame(ids,[int(str(t).removeprefix('Day')) for t in ti],[3,10,17])
        f=f[f.unit.str.fullmatch(r'Clone_\s*\d+')]
        write('cord',f,None,'cond','block','days',dict(author_cells=len(ids),source='GSE276896',dates=[3,10,17],
              design='D3 2/3 GFP+ to measurement; D10 GFP+GlyA-; D17 equal sorted GFPhi/mid GlyA- fractions',
              inference='tagged sampled descendants; absolute culture abundance unavailable'))


def cord_rna():
    sys.path.insert(0,str(CTL))
    from origin import prime
    from prepare import column
    from http_h5 import ByteFile
    from concurrent.futures import ThreadPoolExecutor
    with h5py.File(ByteFile(),'r') as h:
        d=dict(np.load('cord.npz'));rows=d['origin_rows']; groups=d['origin_group'];raw=h['raw/X'];off=raw['indptr'][:].astype('i8')
        prime(raw,off,rows)
        genes=pd.Index(column(h['raw/var'],'Gene')); ix=genes.get_indexer(VOC.gene_symbol); ix=ix[ix>=0]
        pos=np.full(len(genes),-1);pos[ix]=np.arange(len(ix))
        x=np.zeros((len(d['unit']),len(ix)),np.float32); maxerr=0.
        for i,g in zip(rows,groups):
            lo,hi=off[i:i+2];z=raw['data'][lo:hi];j=pos[raw['indices'][lo:hi]]
            maxerr=max(maxerr,abs(float(np.expm1(z.astype(float)).sum())-10000))
            use=j>=0;x[g,j[use]]+=z[use]
        assert maxerr<5, maxerr
        x/=d['c'][:,0,None];d['x']=x;np.savez_compressed('cord-rna.npz',**d)
        print('cord origin expression',len(rows),x.shape,maxerr,flush=True)


def ch():
    def read(k):
        with h5py.File(CH/(k+'.h5')) as h:
            v=h['value'] if 'value' in h else h
            if isinstance(v,h5py.Group):
                codes=v['codes'][:];cats=v['categories'][:].astype(str);return np.where(codes>=0,cats[np.maximum(0,codes)],'')
            return v[:].astype(str)
    f=pd.DataFrame({k:read(k) for k in ['exp_id','condition','sample_day_as_int','matching_status','clone_exp_id','well_id','metacell_name']})
    f['row']=np.arange(len(f));f['day']=f.sample_day_as_int.astype(int)
    # Dates are study/library design only, before selecting any evaluated individual.
    calendar=f[f.condition!='unknown'].groupby(['exp_id','condition']).day.agg(lambda s:sorted(set(s)))
    calendars={k:t for k,t in calendar.items() if len(t)==3}
    f=f[f.matching_status.eq('matched to well')].copy()
    valid=f.well_id.ne('') & ~f.clone_exp_id.str.lower().str.match('^(nan|unknown|-)')
    f=f[valid];f['code']=list(zip(f.exp_id,f.condition));f=f[f.code.isin(calendars)].copy()
    f['days']=f.code.map(calendars);f['d']=[t.index(day) for t,day in zip(f.days,f.day)]
    f['unit']=f.exp_id+'|'+f.condition+'|'+f.well_id+'|'+f.clone_exp_id
    starts=f[f.d==0];ng=starts.groupby(['exp_id','condition','well_id']).unit.nunique()
    good=set(ng[ng==1].index);f=f[[k in good for k in zip(f.exp_id,f.condition,f.well_id)]]
    row0=f.loc[f.d==0,'metacell_name']
    atlas=Path('/root/autodl-tmp/datatset/cHSPCTrack/GSE334867_metacells.h5ad')
    with h5py.File(atlas) as h:
        mc=h['obs/_index'].asstr()[:];mi=pd.Index(mc).get_indexer(row0);assert (mi>=0).all()
        cols=np.flatnonzero(pd.Index(h['var/_index'].asstr()[:]).isin(VOC.gene_symbol))
        obj=h['X']
        if isinstance(obj,h5py.Group):
            from scipy.sparse import csc_matrix
            typ=obj.attrs.get('encoding-type')
            mat=(csc_matrix if typ=='csc_matrix' else csr_matrix)((obj['data'][:],obj['indices'][:],obj['indptr'][:]),shape=obj.attrs['shape'])
            xx=mat[:,cols].toarray()[mi]
        else:xx=np.stack([obj[j][:][cols] for j in np.unique(mi)])[np.searchsorted(np.unique(mi),mi)]
    write('ch',f,xx,'condition','exp_id','days',dict(source='GSE334867',design={str(k):v for k,v in calendars.items()},
          expression='origin author metacell reference composition (transductive); primary full measured RNA benchmark separate',
          sampling='serial half-well sampling plus uncalibrated sequencing/assignment; author joint tag reconstruction',
          cohort='physical well and clone uniquely matched in starting-day mapping, persistent same clone/well ID'))


if __name__=='__main__':
    functions=dict(cord=clades,biddy=biddy,ch=ch,rna=cord_rna)
    for target in sys.argv[1:]:functions[target]()
