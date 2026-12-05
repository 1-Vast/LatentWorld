"""Use the paper's external expression score as auxiliary supervision, never as viability truth."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from openpyxl import load_workbook
from prepare import norm
from score import scores,corr

def coef(x,y):
    mean=x.mean(0);z=x-mean;m=y.mean();scale=np.linalg.norm(z)**2/len(z);K=z@z.T/scale
    dual=cho_solve(cho_factor(K+.5*np.eye(len(K))),y-m)
    return m,mean,z.T@dual/scale

def infer(x,pars):return (x-pars[1])@pars[2]+pars[0]

def main():
    d=np.load('panel.npz');idx=d['indices'];P=d['pairs'];G=d['gold']
    aux=defaultdict(list);w=load_workbook('source8.xlsx',data_only=True,read_only=True)
    it=w['Figure6a'].values;next(it);cols=next(it)
    for l in it:
        if not l or not isinstance(l[0],str):continue
        for name,y in zip(cols[1:],l[1:]):
            if isinstance(name,str) and isinstance(y,(float,int)):aux[tuple(sorted([norm(l[0]),norm(name)]))].append(y)
    A=np.array([np.mean(aux[tuple(k)]) for k in d['names']]);assert np.isfinite(A).all()
    preds=np.load('two-ingredient-forecast.npz')['direct']
    out={};labs=[]
    for strict in ('omit12','omit12_and_ingredients'):
        result={k:np.zeros((3,len(idx))) for k in ('mono_to_teacher','forecast_to_teacher','measured_to_teacher','wrong_forecast_to_teacher')}
        wrong=np.load('two-ingredient-forecast.npz')['direct_wrong']
        for t in range(3):
            M=d['m'][np.arange(3)!=t].mean(0);ma=M[P[:,0]];mb=M[P[:,1]];single=np.c_[ma+mb,np.abs(ma-mb)]
            src=d['y'][np.arange(3)!=t].mean(0)
            for i,j in enumerate(idx):
                train=~np.isin(np.arange(len(A)),idx)
                if strict.endswith('ingredients'):train&=~np.isin(P,P[j]).any(1)
                assert not train[idx].any()
                read=coef(src[train],A[train]);readmono=coef(single[train],A[train])
                result['mono_to_teacher'][t,i]=infer(single[j],readmono)
                result['measured_to_teacher'][t,i]=infer(d['y'][t,j],read)
                result['forecast_to_teacher'][t,i]=infer(preds[t,j],read)
                result['wrong_forecast_to_teacher'][t,i]=infer(wrong[t,j],read)
        for k,y in result.items():
            score=y.mean(0);out[strict+'/'+k]={**scores(G,score),'r_with_authors_published':corr(d['author'],score)}
            labs.append(score)
    out['auxiliary_to_final_author_on_12']=corr(A[idx],d['author']);out['training_pair_count']=len(A)-len(idx)
    Path('readout.json').write_text(json.dumps(out,indent=2))
    np.savez_compressed('readout-arrays.npz',scores=labs)
if __name__=='__main__':main()

