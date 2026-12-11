"""Nested, study-balanced static geometry pool; row membership from formal train manifests."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix
base=Path('/root/autodl-tmp/lcw_corpora_20261204')
out=Path('static');out.mkdir(exist_ok=True);assets=[];pooled=[];study=[];donor=[];globalrows=[]
rng=np.random.default_rng(12611)
with np.load('/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz') as f:
    tr=f['split']=='train';ids=np.flatnonzero((f['source_observed'][tr]&f['target_observed'][tr]).all(0));panel=np.sort(np.random.default_rng(406).choice(ids,32,replace=False));names=f['feature_names'][panel]
catalog=json.loads((base/'large/static/index.json').read_text());assert np.array_equal(np.array(catalog['feature_names'])[panel],names)
for fn in sorted((base/'atlas').glob('*.h5ad')):
    manifest=base/'large/static'/f'{fn.stem}.npz'
    if not manifest.exists():continue
    with np.load(manifest) as m:
        cols=m['columns'][panel];train=m['split']=='train'
        if not train.any() or min(cols)<0:continue
        rowid=m['cell_rows'][train]; dn=m['donor'][train];rid=rowid.ravel(); dg=np.repeat(dn,rowid.shape[1]);sel=rid>=0;rid=rid[sel];dg=dg[sel];rnacols=m['rna_columns']
    meta=json.loads((base/'large/static'/f'{fn.stem}.json').read_text()); layer=meta['layer'];cap=24576
    with h5py.File(fn) as f:
        raw=f[layer];ind=raw['indptr'][:];n=len(ind)-1;ri=np.full(n,-1,dtype='i4');dnames,idx=np.unique(dg,return_inverse=True);ri[rid]=idx
        channel=np.zeros(raw.attrs['shape'][1],bool);channel[rnacols]=True
        cells=[];rows=[];donors=[]
        # Random blocks within each donor avoid scattering HDF5 accesses across the entire matrix.
        for ds in np.unique(ri[ri>=0]):
            eligible=np.flatnonzero(ri==ds);blocks=np.unique(eligible//256);take=min(len(eligible),max(128,cap//len(dnames)));nb=min(len(blocks),int(np.ceil(take/128))+4);pool=rng.choice(blocks,nb,replace=False);c=[];rr=[]
            for b in np.sort(pool):
                lo=b*256;hi=min(n,lo+256);good=np.where(ri[lo:hi]==ds)[0]
                if not len(good):continue
                beg,end=ind[[lo,hi]]; ik=raw['indices'][beg:end];vv=raw['data'][beg:end]
                mat=csr_matrix((vv,ik,ind[lo:hi+1]-beg),shape=(hi-lo,len(channel)))[good]
                tot=np.asarray(mat[:,rnacols].sum(1)).ravel(); ok=tot>0
                if ok.any():
                    c.append(np.log1p(mat[ok][:,cols].toarray()*10000/tot[ok,None]).astype('f4'));rr.append(lo+good[ok])
            if not c:continue
            c=np.vstack(c);rr=np.concatenate(rr);use=rng.choice(len(c),min(take,len(c)),replace=False)
            cells.append(c[use]);rows.append(rr[use]);donors.extend([fn.stem+'/'+str(dnames[ds])]*len(use))
        if not cells:continue
        cells=np.vstack(cells);rows=np.concatenate(rows)
        pooled.append(cells);study.extend([fn.stem]*len(cells));donor.extend(donors);globalrows.extend(rows)
        assets.append({'asset':fn.stem,'pool_rows':len(cells),'train_eligible':len(rid),'donors':len(set(donors)),'layer':layer})
        print(assets[-1],flush=True)
x=np.vstack(pooled);st=np.array(study);dd=np.array(donor)
# Round-robin over sources, random ordering inside each: smaller prefixes are literal subsets.
per=[rng.permutation(np.flatnonzero(st==a)) for a in np.unique(st)]
sequence=[ids[k] for k in range(max(map(len,per))) for ids in per if k<len(ids)]
np.savez_compressed(out/'pool.npz',x=x[sequence],rows=np.array(globalrows)[sequence],study=st[sequence],donor=dd[sequence],panel=panel)
(out/'manifest.json').write_text(json.dumps({'assets':assets,'pool':len(x),'donor_sources':len(np.unique(dd)),'twelve_prefixes':[int(min(2**k,len(x))) for k in range(8,20)]},indent=2))
