import itertools, json
from pathlib import Path

import numpy as np


def rank_one(d):
    w=np.isfinite(d).astype(float)
    v=np.ones(d.shape[1]); z=np.nan_to_num(d)
    for _ in range(100):
        a=(z@v)/np.maximum(1e-20,w@(v*v))
        v=(a@z)/np.maximum(1e-20,(a*a)@w)
    return a[:,None]*v


def analyze():
    z=np.load('data.npz'); d=z['y'][1]-z['y'][0]
    catalog=[]
    for p,v in zip(z['pats'],d):
        m=np.isfinite(v)
        approx=rank_one(v); res=(v-approx)[m]
        row=np.nanmean(v,axis=1,keepdims=True)
        add=row+np.nanmean(v-row,axis=0)
        rowerr=np.nansum((v-row)**2); adderr=np.nansum((v-add)**2)
        allminors=[]
        for i,j in itertools.combinations(range(10),2):
            for k,l in itertools.combinations(range(5),2):
                block=v[[i,j]][:,[k,l]]
                if np.isfinite(block).all():
                    allminors.append(abs(block[0,0]*block[1,1]-block[0,1]*block[1,0]))
        catalog.append(dict(patient=str(p),n=int(m.sum()),rank1_rmse=np.sqrt(np.mean(res**2)),row_rmse=np.sqrt(rowerr/m.sum()),additive_rmse=np.sqrt(adderr/m.sum()),rank1_energy_share=1-np.sum(res**2)/np.sum(v[m]**2),rank1_centered_r2=1-np.sum(res**2)/np.sum((v[m]-v[m].mean())**2),rank1_gain_over_row=1-np.sum(res**2)/rowerr,rank1_gain_over_additive=1-np.sum(res**2)/adderr,nonzero_minors=int(sum(q>1e-9 for q in allminors)),minors=len(allminors),median_abs_minor=float(np.median(allminors)),max_abs_minor=float(np.max(allminors))))
    out={'patients':catalog}
    out['median']={n:float(np.median([v[n] for v in catalog])) for n in catalog[0] if n!='patient'}
    out['nonzero_minors']=sum(a['nonzero_minors'] for a in catalog);out['minors']=sum(a['minors'] for a in catalog)
    Path('bliss-structure.json').write_text(json.dumps(out,indent=2));print(out['median'],out['nonzero_minors'],out['minors'])


if __name__=='__main__':
    analyze()

