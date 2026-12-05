"""Replicate-resolved menus and independently measured RNA for the external studies."""
import gzip,re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyreadr

def cpm(x):
    x=np.asarray(x,float)
    assert np.isfinite(x).all() and np.all(x>=0) and np.all(x.sum(axis=1)>0)
    return np.log1p(x*1e6/x.sum(axis=1,keepdims=True))

def chla():
    root=Path('raw/es');z=pyreadr.read_r(str(root/'all_raw_counts.rds'))[None]
    # Counts for duplicated official symbols contribute to that symbol's library total.
    z=z.dropna(subset=['gene_symbol']).groupby(['sample_id','gene_symbol'],observed=True).raw_count_avg.sum().unstack(fill_value=0)
    X=dict(zip(z.index.astype(str),cpm(z.to_numpy())))
    cycles=sum(([f'vdc{k}',f'ec{k}'] for k in range(1,6)),[])
    ids=[];stages=[];M=[];S=[];P=[];keys=[];slots={m:[] for m in ['high','low','all']}
    labels={};excluded=[]
    for t,cycle in enumerate(cycles):
        a=pyreadr.read_r(str(root/(cycle+'_cs_processed.rds')))[None]
        a=a.loc[~a.drug.isin(['DMSO','STS'])].copy()
        for c in ['drug','tech_rep','ev_rep']:a[c]=a[c].astype(str)
        a=a.groupby(['ev_rep','drug','dose_conc','tech_rep'],observed=True).value_norm.mean().reset_index()
        for g in range(1,8):
            middle=f'{cycle}.{g}';prior=f'{cycles[t-1]}.{g}' if t else 'wt.0'
            if middle not in X:continue
            b=a[a.ev_rep==str(g)].pivot(index=['drug','dose_conc'],columns='tech_rep',values='value_norm').sort_index()
            # Protocol doses may differ between cycles. The ordered within-drug dose position
            # defines the same candidate across cycles. Numeric concentrations stay in metadata.
            ds=b.reset_index()[['drug','dose_conc']];ds['j']=ds.groupby('drug').cumcount()+1
            b.index=pd.MultiIndex.from_arrays([ds.drug,ds.j])
            groups=b.groupby(level=0,sort=True)
            views={'high':groups.tail(1),'low':groups.head(1),'all':b}
            old={};sub={}
            for m,v in views.items():
                lab=[f'{n}|{k}' if m=='all' else n for n,k in v.index]
                old[m]=lab;sub[m]=-v[['1','2','3']].to_numpy()
            if not all(np.isfinite(v).all() for v in sub.values()):
                excluded.append(middle);continue
            if not labels: labels=old
            if old!=labels: raise ValueError('Action identifiers differ between study stages '+middle)
            for m in views: slots[m].append(sub[m])
            ids.append(str(g));stages.append(cycle);keys.append((middle,prior))
            M.append(X[middle]);S.append(X.get(prior,X['wt.0']));P.append(prior in X)
    base=dict(ids=np.array(ids),stage=np.array(stages),mid=np.array(M),start=np.array(S),wt=X['wt.0'],paired=np.array(P),keys=keys,excluded=excluded,acts=labels)
    return SimpleNamespace(**base,reps={m:np.array(v) for m,v in slots.items()})

def os_panel():
    root=Path('raw/os')
    ids=pd.read_csv(root/'count_obs.tsv',sep='\t').id
    x=pd.read_csv(root/'count_mat.tsv',sep='\t',header=None);assert x.shape[1]==len(ids)
    X=dict(zip(ids,cpm(x.to_numpy().T)))
    a=pd.read_csv(root/'drc_parameters.csv');a=a[(a.Parameter=='ic50')&(a.variable=='MLE')].copy()
    b=a[a.Replicate_type=='Baseline'].groupby('Drug').value.median()
    a=a[a.Replicate_type=='Experimental'].copy()
    a['score']=-np.log2(a.value.where(a.value>0)/a.Drug.map(b.where(b>0)))
    y=a.pivot(index=['Replicate','Cycle_Num'],columns='Drug',values='score').sort_index()
    rows=[];incomplete=0
    for (g,num),v in y.iterrows():
        if not np.isfinite(num):continue
        t=int(num);end=g+'C'+str(t);prev=g+'C'+str(t-1)
        if end not in X or prev not in X:continue
        if not np.isfinite(v.to_numpy()).all():incomplete+=1;continue
        rows.append((g,'C'+str(t),X[prev],X[end],v.to_numpy()))
    return rows,list(y.columns),incomplete

def dalin():
    root=Path('raw');soft=gzip.open(root/'GSE166425_family.soft.gz','rt').read()
    lookup={}
    for chunk in soft.split('^SAMPLE = ')[1:]:
        title=re.search('!Sample_title = (.+)',chunk).group(1).strip()
        sid=re.search('!Sample_description = D20-(\\d+)',chunk).group(1)
        lookup[title.replace(' ','_')]=sid
    counts=pd.read_csv(root/'GSE166425_countTable.csv.gz'); X=dict(zip(lookup,cpm(counts[list(lookup.values())].to_numpy().T)))
    yp=pd.read_excel(next(root.glob('*MOESM6*')),sheet_name='log2FCs',index_col=0)
    names=[g for g in lookup if g.startswith('Pac_')];yy=yp.loc[names].apply(pd.to_numeric,errors='coerce')
    valid=yy.notna().all();acts=list(yy.columns[valid])
    rows=[(g,'pac',X['Parental'],X[g],-yy.loc[g,acts].to_numpy(float)) for g in names]
    return rows,acts,{'submitted':len(yy.columns),'missing_by_drug':yy.isna().sum().astype(int).to_dict()}

