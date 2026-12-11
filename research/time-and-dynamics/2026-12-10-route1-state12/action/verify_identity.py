from pathlib import Path
import numpy as np, json
import pandas as pd
import pyreadr
from itertools import combinations
base=Path('/root/autodl-tmp')
raw=base/'lcw_stage2_direction100_20261204/raw/es'
old=base/'lcw_different100_8mTduj'
rna=pyreadr.read_r(str(raw/'all_raw_counts.rds'))[None]
tab=rna.dropna(subset=['gene_symbol']).groupby(['sample_id','gene_symbol'],observed=True).raw_count_avg.sum().unstack(fill_value=0)
xx=np.log1p(1e6*tab.to_numpy()/tab.sum(1).to_numpy()[:,None])
transcript=dict(zip(tab.index.astype(str),xx))
previous=['vdc2','ec2','vdc3']
stages=['ec2','vdc3','ec3']
meta=json.load(open(old/'metadata.json'))
groups=sorted(set.intersection(*[set(meta[s+'_low']['ids']) for s in stages]))
error=[]; records=[]
with np.load(old/'stages.npz') as z:
    for prior,stag in zip(previous,stages):
        f=pyreadr.read_r(str(raw/(stag+'_cs_processed.rds')))[None]
        f=f[~f.drug.isin(['STS','DMSO'])].copy()
        f['tech_rep']=f.tech_rep.astype(str)
        f['ev_rep']=f.ev_rep.astype(str)
        k=stag+'_low'
        for g in groups:
            idx=meta[k]['ids'].index(g)
            record=f[f.ev_rep==g].pivot_table(index=['drug','dose_conc'],columns='tech_rep',values='value_norm',aggfunc='mean',observed=True).sort_index().reindex(columns=['1','2','3']).groupby(level=0).head(1)
            assert list(record.index.get_level_values(0))==meta[k]['acts']
            for a,b in [(transcript[prior+'.'+g],z[k+'_start'][idx]),(transcript[stag+'.'+g],z[k+'_mid'][idx]),(-record.to_numpy(),z[k+'_assays'][idx])]:
                error.append(float(abs(a-b).max()))
            records.append(dict(origin=g,first=prior+'.'+g,middle=stag+'.'+g,function=f'{stag}/ev_rep={g}',technical=[1,2,3]))
replay={}
for f in sorted(Path('results').glob('*_predictions.npz')):
    with np.load(f) as a,np.load(Path('replay')/f.name) as b:
        assert a.files==b.files
        for k in a.files:
            assert np.array_equal(a[k],b[k]);replay[f.name]=replay.get(f.name,0)+1
res=dict(CHLA9=dict(verified_menu_rows=len(records),RNA_max_relative_numerical_difference_and_functional_max_abs=max(error),sources=records),replay_arrays=replay,duplicate_fit_summary_identical=Path('results/summary.json').read_bytes()==Path('replay/summary.json').read_bytes())
Path('results/identity.json').write_text(json.dumps(res,indent=2));print(len(records),max(error),replay)
