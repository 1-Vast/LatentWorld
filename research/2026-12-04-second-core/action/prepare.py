"""Join experimental endpoints to the official RNA vocabulary on the authorized server."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pyreadr


BASE=Path('/root/autodl-tmp')
VOCAB=BASE/'lcw_corpora_20261204/catalog/genes.tsv'
ES=BASE/'lcw_stage2_direction100_20261204/raw/es'
CHLA=BASE/'lcw_different100_8mTduj'
A673=BASE/'lcw_stage2_amplitude50_20261204'


def frame(p):
    return next(iter(pyreadr.read_r(str(p)).values()))


def project(counts,target):
    assert counts.index.is_unique
    positive=counts.sum(0)
    assert (positive>0).all() and (counts.min(0)>=0).all()
    keep=target.isin(counts.index)
    return np.log1p(counts.loc[target[keep],:].T.multiply(10000/positive,axis=0)),keep


def save(name,start,mid,out,groups,stage,acts,mask,genes):
    dirs=Path('panels');dirs.mkdir(exist_ok=True)
    np.savez_compressed(dirs/(name+'.npz'), start=np.asarray(start,float), middle=np.asarray(mid,float),
                        y=np.asarray(out,float), group=np.asarray(groups,str), stage=np.asarray(stage,str),
                        actions=np.asarray(acts,str),mask=mask,genes=np.array(genes,str))
    bystage={p:int(sum(np.array(stage)==p)) for p in sorted(set(stage))}
    return dict(groups=len(set(groups)),stages=bystage,observations=len(groups),actions=len(acts),measured=int(sum(mask)))


def chla(genes):
    raw=frame(ES/'all_raw_counts.rds')
    ct=raw.dropna(subset=['gene_symbol']).groupby(['gene_symbol','sample_id'],observed=True).raw_count_avg.sum().unstack(fill_value=0)
    expr,m=project(ct,genes.gene_symbol)
    meta=json.loads((CHLA/'metadata.json').read_text())
    seq=[w+str(i) for i in range(1,6) for w in ['vdc','ec']]
    s=[];d=[];v=[];groups=[];stages=[];acts=None
    with np.load(CHLA/'stages.npz') as ar:
        for label,dct in meta.items():
            if not label.endswith('_low') or len(dct['ids'])<5:continue
            st=label.split('_')[0];pr=seq[seq.index(st)-1]; newacts=dct['acts']
            if acts is None: acts=newacts
            assert acts==newacts
            for i,g in enumerate(dct['ids']):
                s.append(expr.loc[pr+'.'+g].to_numpy());d.append(expr.loc[st+'.'+g].to_numpy())
                v.append(ar[label+'_assays'][i].mean(-1));groups.append(g);stages.append(st)
    return save('CHLA',s,d,v,groups,stages,acts,m,genes.gene_id)


def a673(genes):
    sys.path.insert(0,str(A673));import data
    wd=Path.cwd();os.chdir(A673)
    try:main,_=data.ewing()
    finally:os.chdir(wd)
    raw=frame(A673/'raw/expr_data_lab.rds');x,mask=project(raw,genes.gene_symbol)
    starts=[x.loc['A'+g] for g in main.ids]
    mids=[x.loc[t[1]+g] for t,g in zip(main.context,main.ids)]
    return save('A673',starts,mids,main.y,main.ids,main.context,main.acts,mask,genes.gene_id)


def pdtx(genes):
    root=Path('raw')
    c=frame(root/'PDXModDynTNBC_ExprUntreated.Rdata')
    c.index=[s.split('.')[0] for s in c.index]
    c=c.groupby(c.index).sum();x,mask=project(c,genes.gene_id)
    m=frame(root/'PDXModDynTNBC_MetaUntreated.Rdata')
    trmeta=frame(root/'PDXModDynTNBC_MetaTrial.Rdata')
    ref={}
    for g,rows in m.groupby('Model'):
        if g not in {'PAR1006','PAR1022','PAR1040','PAR1141'}:continue
        xg=x.loc[rows['Sample name']].to_numpy()
        # Each source mouse has one vote; adjacent pieces from a tumor share a mouse.
        ref[int(g[3:])]=np.mean([xg[rows.Mouse_number.to_numpy()==u].mean(0) for u in rows.Mouse_number.unique()],axis=0)
    d=pd.read_csv(root/'input%20data.csv')
    avg=d.groupby(['Model','Previous_treatment','Drug','Concentration']).Response.mean()
    ids=sorted(set(d.Model));acts=sorted(set.intersection(*[set(d.Drug[(d.Model==g)&(d.Previous_treatment==s)]) for g,s in avg.index.droplevel([2,3]).unique()]))
    src=[];result=[];groups=[];stage=[]
    for g,s in avg.index.droplevel([2,3]).unique():
        if s=='Untreated' or any(s not in set(d.Previous_treatment[d.Model==z]) for z in ids):continue
        # Mean response across the same 7 log-spaced concentrations in each drug.
        yy=[]
        for a in acts:
            zz=avg[g,s,a].sort_index()
            assert np.allclose(zz.index,[.01,.03,.1,.3,1,3,10])
            yy.append(float(np.trapz(zz.to_numpy(),x=np.log10(zz.index))/3/100))
        src.append(ref[g]);result.append(yy);groups.append(str(g));stage.append(s)
    q=save('PDTX',src,np.full_like(src,np.nan),result,groups,stage,acts,mask,genes.gene_id)
    q['midpoint_trial_RNA']=trmeta.groupby('Model').size().to_dict()
    q['all_ex_vivo_histories']=int(len(avg.index.droplevel([2,3]).unique()))
    q['screen_columns']=list(d.columns);q['author_reporters']=sorted(set(d.Drug));q['matched_reporters']=acts
    info=frame(root/'P1040.RData')
    q['in_vivo']={'mice':info.Mouse.nunique(),'observations':len(info),'arms':[dict(history=str(a),sampling=str(b),second=str(c),n=int(n)) for (a,b,c),n in info.groupby(['Previous_Treatment','Previous_Sampling','Cohort'],observed=True).Mouse.nunique().items()]}
    return q


if __name__=='__main__':
    genes=pd.read_csv(VOCAB,sep='\t')
    assert len(genes)==2048
    meta={key:fn(genes) for key,fn in [('CHLA',chla),('A673',a673),('PDTX',pdtx)]}
    meta['vocabulary_sha256']=hashlib.sha256(VOCAB.read_bytes()).hexdigest()
    Path('admission.json').write_text(json.dumps(meta,indent=2))
