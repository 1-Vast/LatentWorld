import glob,json
from pathlib import Path
import numpy as np
import h5py
from scipy.sparse import csr_matrix
from study import f
raw=glob.glob('/root/autodl-tmp/datatset/sci-Plex3/*.h5ad')[0]
with h5py.File(raw) as H:
    def cat(group,col):
        t=group[col]
        return t['categories'].asstr()[:].astype(str),t['codes'][:]
    ob=H['obs'];names=('cell_line','replicate','plate','perturbation','well')
    lookup={};code={}
    for name in names:
        categories,cc=cat(ob,name);lookup[name]=dict(zip(categories,range(len(categories))));code[name]=cc
    hh=ob['time'][:].astype(int);dose=ob['dose_value'][:].astype(int)
    table=np.stack([code['cell_line'],code['replicate'],code['plate'],hh,code['perturbation'],dose,code['well']],axis=1)
    uct,rev=np.unique(table,axis=0,return_inverse=True)
    gl,invg=np.unique(f['group'],return_inverse=True)
    source={}
    dest={}
    for i in range(len(f['label'])):
        c,r,p,t,d,q,w=f['label'][i]
        head=(lookup['cell_line'][c],lookup['replicate'][r],lookup['plate'][p],int(float(t)))
        source[head]=len(f['label'])+invg[i]
        dest[head+(lookup['perturbation'][d],int(float(q)),lookup['well'][w])]=i
    ids=np.array([source.get(tuple(row[:4]),-1) if row[4]==lookup['perturbation']['control'] and row[5]==0 else dest.get(tuple(row),-1) for row in uct])
    stream=ids[rev];cnt=np.bincount(stream[stream>=0],minlength=len(gl)+len(f['label']))
    cats,codes=cat(H['var'],'ensembl_id');gene=cats[codes];axis=np.array([np.where(gene==g)[0].item() for g in f['rna']])
    xx=H['X'];ptr=xx['indptr'][:];accum=np.zeros((len(cnt),len(axis)))
    for i in range(0,len(stream),4096):
        j=min(i+4096,len(stream));ix=stream[i:j];good=ix>=0
        if not good.any():continue
        lo,hi=ptr[i],ptr[j]
        mat=csr_matrix((xx['data'][lo:hi],xx['indices'][lo:hi],ptr[i:j+1]-lo),shape=(j-i,len(gene)))[good]
        depths=np.asarray(mat.sum(axis=1,dtype=np.float64)).ravel()
        vals=np.log1p(mat[:,axis].toarray().astype('float64')*10000/depths[:,None])
        np.add.at(accum,ix[good],vals)
    n=len(f['label']);means=accum/cnt[:,None]
    Y=means[:n];X=means[n:][invg]
    assert np.array_equal(cnt[:n],f['count']) and np.isfinite(means).all()
    diffs=[float(np.max(abs(X-f['x']))),float(np.max(abs(Y-f['y'])))]
    assert max(diffs)<3e-6
    np.savez_compressed('rawcheck.npz',x=X,y=Y,counts=cnt,gene=f['rna'])
    out=dict(source=raw,source_rows=len(stream),used_cells=int(cnt.sum()),groups=len(gl),treatment_wells=n,max_abs=diffs)
    Path('rawcheck.json').write_text(json.dumps(out,indent=2));print(out)
