from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
LUNG=BASE/'lcw_functional_branch30_20261203'
FUSION=BASE/'lcw_multistream_20261203/fusion'
sys.path.insert(0,str(LUNG));sys.path.insert(0,str(FUSION))
from panel import load,expr
from sheets import rows
from interface import load_encoder,_encode
import torch

def build():
    torch.set_num_threads(1)
    lines,genes,actions,x,_,_,_,_=load(LUNG)
    sym=np.load(FUSION/'schema.npz')['symbol']
    lookup={g:i for i,g in enumerate(genes)}
    axis=[g for g in sym if g in lookup][:64]
    assert len(set(axis))==64
    cols=[lookup[g] for g in axis]
    h,gene=expr(LUNG/'raw/dtp_rna.gz')
    y=np.stack([gene[g] for g in genes],1)
    phases=['DMSO','osi_acute','osi_DTP','short_wash','long_wash']
    biological=np.full((len(lines),5,3,len(genes)),np.nan,np.float32)
    for i,line in enumerate(lines):
        for j,phase in enumerate(phases):
            ids=np.flatnonzero(np.char.startswith(h,line+'_'+phase+'_'))
            if len(ids):
                assert len(ids)==3
                biological[i,j]=y[ids]
    def logcp10k(a):
        value=np.expm1(a*np.log(2)).clip(0)
        return np.log1p(10000*value/np.maximum(value.sum(-1,keepdims=True),1))
    out=dict(lines=lines,genes=axis,gene_symbols=genes,source_panel=x[:,cols],obs_panel=biological[:,:,:,cols],
             source_all=x.astype('f4'),longdays=[3,0,10,0,4,7])
    assert lines==['H1975','HCC2279','HCC2935','HCC4006','HCC827','PC9']
    for name,path in [('full',FUSION/'full-best.pt'),('rna',FUSION/'rna-best.pt'),
                      ('random',BASE/'lcw_multistream_20261203/integration/native/random.pt')]:
        ck=load_encoder(path); obs=biological.reshape(-1,len(genes));valid=np.isfinite(obs[:,0])
        train_phase=name=='full'
        ze,unused=_encode(ck,logcp10k(x),genes,'logcp10k',train_phase)
        q,time=_encode(ck,logcp10k(obs[valid]),genes,'logcp10k',train_phase)
        zz=np.full((len(obs),32),np.nan,np.float32);zz[valid]=q
        tt=np.full(len(obs),np.nan,np.float32);tt[valid]=time
        out['z_'+name]=ze;out['zt_'+name]=zz.reshape(len(lines),5,3,32)
        out['t_'+name]=unused;out['tt_'+name]=tt.reshape(len(lines),5,3)
    act={v:i for i,v in enumerate(actions)}
    scores=defaultdict(list)
    table=list(rows(LUNG/'raw/dtp2.xlsx'))
    arr=[]
    for r in table[2:]:
        key=(str(r[1]).strip(),r[2])
        if key not in act or r[0] not in lines or str(r[4]).lower() not in ('upfront','sequential'):continue
        if not all(isinstance(r[i],(float,int)) and np.isfinite(r[i]) for i in (5,6,7)) or r[5]<=0:continue
        i=lines.index(r[0]);f=int(str(r[4]).strip().lower()=='sequential');a=act[key];val=1-r[6]/r[5]
        scores[i,f,r[5],r[7],a].append(val);arr.append((i,f,a,val,r[5],r[7]))
    blocks=defaultdict(dict)
    for (i,f,c1,c2,a),v in scores.items():
        blocks[i,f,c1,c2][a]=float(np.median(v))
    gs=[]
    for (i,f,c1,c2),dd in sorted(blocks.items()):
        if len(dd)>=2:
            gs.append(dict(i=i,f=f,actions=list(sorted(dd)),u=[dd[a] for a in sorted(dd)],controls=[c1,c2]))
    util=np.empty((len(lines),2,len(actions)));spread=np.zeros_like(util)
    arr=np.array(arr)
    for i,f,a in np.ndindex(util.shape):
        vals=arr[(arr[:,0]==i)&(arr[:,1]==f)&(arr[:,2]==a),3]
        util[i,f,a]=np.median(vals) if len(vals) else np.nan
        spread[i,f,a]=np.median(np.abs(vals-np.median(vals))) if len(vals)>1 else np.nan
    keep=np.where(np.isfinite(util).all((0,1)))[0]
    assert len(keep)>=4
    mapping={int(k):i for i,k in enumerate(keep)}
    util=util[:,:,keep];spread=spread[:,:,keep];actions=[actions[k] for k in keep]
    arr=arr[np.isin(arr[:,2],keep)].copy();arr[:,2]=[mapping[int(v)] for v in arr[:,2]]
    new=[]
    for g in gs:
        ok=[i for i,a in enumerate(g['actions']) if a in mapping]
        if len(ok)>=2:new.append(dict(g,actions=[mapping[g['actions'][i]] for i in ok],u=[g['u'][i] for i in ok]))
    gs=new
    out.update(utility=util,spread=spread,action_label=[str(a[0]) for a in actions],dose=[float(a[1]) for a in actions],records=arr)
    np.savez_compressed(HERE/'data.npz',**out)
    (HERE/'groups.json').write_text(json.dumps(gs))
    print(lines,len(gs),np.bincount([v['f'] for v in gs]),util.shape,len(arr),axis[:3],sum(g in lookup for g in sym))
if __name__=='__main__':build()
