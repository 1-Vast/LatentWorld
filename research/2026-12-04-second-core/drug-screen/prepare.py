"""Reconstruct two external sequential drug screens exclusively from author data."""
from pathlib import Path
import csv
import gzip
import json
import numpy as np
import openpyxl
import pandas as pd

RAW=Path('raw')
VOC=pd.read_csv('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv',sep='\t')
DRUGS=['Pazopanib','Regorafenib','Sitravatinib','Anlotinib','Infigratinib']


def sarcoma():
    f=next(RAW.glob('42003*.xlsx'));w=openpyxl.load_workbook(f,read_only=True,data_only=True)
    vals={s.title:list(s.values) for s in w}
    yc=[];sigma=[];bio=[];actions=DRUGS[:]
    for line in ('A204','G402'):
        curves=[];sdrows=[];ns=[]
        for j in range(5):
            if line=='A204':
                sheet,start,off=('Figure 2',20+14*j,3) if j<4 else ('Figure 5',68,2)
            else:
                sheet,start,off=('Supp 3',27,1+j*18) if j<4 else ('Supp 5',4,1)
            arr=vals[sheet][start-1:start+9];t=np.array([r[off-1] for r in arr],float)
            assert np.all(np.diff(t)>0) and abs(t[0]+10)<1e-4 and abs(t[-1]+5)<1e-4, (line,j,t)
            curves.append(np.array([[r[off+3*i] for r in arr] for i in range(5)],float))
            sdrows.append(np.array([[r[off+3*i+1] for r in arr] for i in range(5)],float))
            ns.append(np.array([[r[off+3*i+2] for r in arr] for i in range(5)],float))
        c=np.stack(curves,1);sd=np.stack(sdrows,1);n=np.stack(ns,1);assert np.isfinite(c).all()
        # The plotted lowest coordinate is the 100% reference. Score the shared
        # measured 1 nM to 10 micromolar window, which has nine concentration points.
        assert np.allclose(c[:,:,0],100,atol=.02) and abs(t[1]+9)<1e-6
        yc.append(1-np.trapz(c[:,:,1:],t[1:],axis=-1)/400);sigma.append(sd);bio.append(n)
    text=pd.read_csv(RAW/'sts-full.gz',sep=r'\s+',index_col=0)
    text.index=text.index.str.split('.').str[0];text=text[~text.index.duplicated()].reindex(VOC.gene_id).dropna(subset=['gene_name'])
    genes=text.index.to_numpy(dtype=str)
    x=[];m=[];groups=[];stage=[];y=[]
    for i,line in enumerate(['A204','G402']):
        for j,tag in enumerate(['Paz','Reg','Sit','Anlo']):
            pc=[c for c in text.columns if c.startswith(line+'_n')];mc=[c for c in text.columns if c.startswith(line) and tag+'R_' in c];assert len(pc)==len(mc)==2
            x.append(np.log1p(text[pc]).mean(axis=1).to_numpy());m.append(np.log1p(text[mc]).mean(axis=1).to_numpy())
            groups.append(line);stage.append(tag);y.append(yc[i][j+1])
    np.savez_compressed('sarcoma.npz',start=x,middle=m,group=groups,stage=stage,y=y,actions=actions,genes=genes,
                    parental_utility=np.array(yc)[:,0],dose_sd=sigma,dose_n=bio,dose=t)
    print('sarcoma',len(groups),len(genes),len(actions),'dose including reps',np.unique(bio),flush=True)
    # A204 58 by 4 genuine first interventions, but no second independent parent for this entire menu.
    ro=vals['Figure 5'][3:61];xx=np.array([[v[j] for v in ro] for j in [2,6,10,14,18]],float)
    drugs=np.asarray([v[1] for v in ro]);assert all(all(v[j]==v[1] for j in [5,9,13,17]) for v in ro)
    np.savez_compressed('A204-full-menu.npz',viability=xx,drug=drugs,stage=['parent','Paz','Reg','Sit','Anlo'])
    print('A204 fixed-dose stage/menu',xx.shape,flush=True)


def lymphoma():
    m={}
    for ln in gzip.open(RAW/'lym-series.gz','rt'):
        if ln.startswith(('!Sample_title','!Sample_description')):
            row=next(csv.reader([ln],delimiter='\t'));m[row[0]]=row[1:]
    names=m['!Sample_title'];ids=[s.split('-')[-1] for s in m['!Sample_description']];assert len(names)==len(ids)==len(set(ids))
    tt=pd.read_csv(RAW/'lymphoma-genes.gz',index_col=0); rowid=tt.pop('ensembl_gene').str.split('.').str[0].to_numpy()
    tt=tt.loc[:,ids];rna=np.log1p(tt.to_numpy(dtype=float)/tt.sum(0).to_numpy()*10000).T
    assert np.isfinite(rna).all();ii={g.replace(' ','_'):k for k,g in enumerate(names)}
    p=next(RAW.glob('s3-*6_ESM.xlsx'))
    y=pd.read_excel(p,sheet_name='log2FCs',index_col=0).apply(pd.to_numeric,errors='coerce')
    matched=[n for n in ii if n.startswith('Pac_') and n in y.index]
    yy=y.loc[matched];drug=yy.columns[yy.notna().all(0)]
    assert len(matched)>=14 and len(drug)>=3
    np.savez_compressed('lymphoma.npz',start=np.repeat(rna[ii['Parental']][None],len(matched),axis=0),
                    middle=rna[[ii[n] for n in matched]],group=matched,stage=['Paclitaxel']*len(matched),actions=drug.to_numpy(dtype=str),
                    y=-yy[drug].to_numpy(float),genes=rowid.astype(str))
    print('lymphoma',matched,drug.tolist(),tuple(rna.shape),flush=True)


if __name__=='__main__':
    import sys
    for k in sys.argv[1:]:{'lymphoma':lymphoma,'sarcoma':sarcoma}[k]()
