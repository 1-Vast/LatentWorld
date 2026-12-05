"""Read public physical RNA observations and the 12 independently measured viability pairs."""
from pathlib import Path
from collections import defaultdict
import json
import re
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,'/root/autodl-tmp/lcw_functional_branch30_20261203/deps')
from openpyxl import load_workbook

def norm(s):
    return re.sub('[^a-z0-9]','',s.lower()).replace('imatininb','imatinib').replace('imatinibmesylate','imatinib')
def main():
    G=pd.read_csv('raw-matrix.csv.gz',index_col=0)
    labels=pd.read_csv('meta.csv.gz',index_col=0)
    assert G.columns.is_unique and labels.index.is_unique and set(G.columns)==set(labels.index)
    labels=labels.loc[G.columns].copy();labels['A']=labels.Drug1.map(norm);labels['B']=labels.Drug2.map(norm)
    formal=np.load('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz')['genes']
    take=[g for g in formal if g in G.index]
    total=G.sum(0).values;val=np.log1p(10000.*G.loc[take].T.to_numpy()/total[:,None])
    P=sorted({tuple(sorted([a,b])) for a,b in zip(labels.A,labels.B) if 'dmso' not in [a,b] and a!=b})
    D=sorted({a for pair in P for a in pair})
    all_m=[];all_t=[];ctrl=[];wells={}
    for rep,rows in labels.groupby('Run'):
        mono=defaultdict(list);comb=defaultdict(list);veh=[]
        for k,z in rows.iterrows():
            a,b=z.A,z.B;v=val[labels.index.get_loc(k)]
            if a==b=='dmso':veh.append(v)
            elif a=='dmso' or b=='dmso':mono[b if a=='dmso' else a].append(v)
            elif a!=b:comb[tuple(sorted([a,b]))].append(v)
        base=np.mean(veh,0);all_m.append(np.stack([np.mean(mono[k],0)-base for k in D]));all_t.append(np.stack([np.mean(comb[k],0)-base for k in P]));ctrl.append(base)
        wells[rep]=dict(controls=len(veh),singles=sum(map(len,mono.values())),double_treatment_samples=sum(map(len,comb.values())),unique_pairs=len(comb))
    w=load_workbook('source8.xlsx',read_only=True,data_only=True)
    rows=[a[:3] for a in w['Figure6b'].values][2:]
    F=[];published=[];exp=[]
    for pair,guess,actual in rows:
        if not isinstance(pair,str) or not isinstance(actual,(int,float)):continue
        key=tuple(sorted(norm(s) for s in pair.split('_')))
        assert key in P,key
        F.append(P.index(key));published.append(guess);exp.append(actual)
    assert len(F)==12 and len(set(F))==12
    ids=np.array([[D.index(a),D.index(b)] for a,b in P])
    np.savez_compressed('panel.npz',m=np.stack(all_m),y=np.stack(all_t),drugs=D,pairs=ids,names=np.asarray(P),genes=take,indices=F,gold=exp,author=published,vehicle=ctrl)
    meta=dict(full_series='GSE174696',dataset='GSE174695',source_genes=len(G),official_genes_covered=len(take),total_RNA_samples=len(labels),read_depth=np.quantile(total,[0,.1,.5,.9,1]).tolist(),drugs=len(D),pairs=len(P),repeats=wells,validated_names=[P[k] for k in F],n_true_positive=int(sum(np.array(exp)>0)),time_RNA_h=12,time_viability_h=48)
    Path('panel.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':main()

