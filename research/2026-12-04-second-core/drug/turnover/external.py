"""Cross-study transfer from physical multiwell counts to independently tracked families."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import poisson
from model import LIMIT, folds, offspring, transform

FILES={'replicate_48':['counts56428388.csv','ae55aacf1f6549b04471f9d9d68e6cfe'],'dose_12':['counts56428391.csv','010489434a9e563f4f23afa304c70aca']}

def counts(file,md5):
    assert hashlib.md5(Path(file).read_bytes()).hexdigest()==md5
    raw=pd.read_csv(file)
    assert np.array_equal(raw.intersect_live_cells,raw.tot_cells-raw.intersect_dead_cells)
    data=raw[raw.concentration.eq(12.5)]
    assert not data.duplicated(['well','img','Elapsed']).any()
    fields=data.pivot(index=['well','seed','img'],columns='Elapsed',values='intersect_live_cells')
    return fields,dict(wells=data.well.nunique(),fields=len(fields),rows=len(data),negative_readings=int((data.intersect_live_cells<0).sum()))

def moments(fields,s,e):
    d=fields[[s*12,e*12]].copy()
    d.columns=['n','y'];d=d.reset_index()
    ok=d[d.n.gt(0)&d.y.ge(0)]
    ms=[];vs=[];ws=[]
    for seed,rows in ok.groupby('seed'):
        n=rows.n.to_numpy(dtype=float);y=rows.y.to_numpy(dtype=float)
        m=y.sum()/n.sum()
        wells=rows.groupby('well')[['n','y']].sum()
        # One aggregate per well and intercept fitted once per initial density/marker.
        vw=((wells.y-wells.n*m)**2 / wells.n).sum()/(len(wells)-1.)
        # Weighted residual only after subtracting that well's own observed growth.
        local=wells.y/wells.n
        residual=y-n*local.loc[rows.well].to_numpy()
        vf=np.sum(residual**2/n)/(len(rows)-len(wells))
        ms.append(m);vs.append(vw);ws.append(vf)
    return dict(m=float(np.mean(ms)),well=float(np.mean(vs)),within=float(np.mean(ws)),excluded=int(len(d)-len(ok)))

def exposure(m,h):
    return m*h*np.expm1(np.log(m))/np.log(m) if abs(m-1)>1e-9 else float(h)

def kernel(m,scalar,h,method):
    grid=np.arange(LIMIT+1)
    if method=='poisson':
        p=poisson.pmf(grid[None,:],(m*grid)[:,None]);p[:,-1]+=np.maximum(0,1-p.sum(1))
        return p/p.sum(1,keepdims=True)
    if method=='minimum':return offspring(m,max(0.,1.-m),0.)
    # s=b+d estimated from Var(N|1)=s*m*(m-1)/g, g=log(m)/h.
    v=scalar*exposure(m,h)
    return offspring(m,transform(m,v),0.)

def evaluate():
    families=[x for x in json.loads(Path('families.json').read_text()) if x['study']=='HCT116']
    groups=folds(families,'HCT116')
    trusted=json.loads(Path('locked/params.json').read_text())
    rows=[];distributions=[];details={};grid=np.arange(LIMIT+1)
    for plate,file in FILES.items():
        fields,meta=counts(*file);details[plate]={'source':meta,'parameters':{}}
        dim={}
        for s in range(1,5):
            for e in range(s+1,min(s+3,6)):
                info=moments(fields,s,e);dim[s,e]=info
                details[plate]['parameters'][f'{12*s}-{12*e}']=info
        for fold,held in enumerate(groups):
            for fit in ['plate_only','family_calibrated_mean']:
                for method in ['poisson','minimum','well','within']:
                    kernels={}
                    for (s,e),r in dim.items():
                        h=(e-s)*12;mu=r['m'] if fit=='plate_only' else trusted[f'HCT116/{fold}/cisplatin-12.5/{s}-{e}']['mu']
                        scalar=r.get(method,0)/exposure(r['m'],h)
                        kernels[s,e]=kernel(mu,scalar,h,method)
                    for s in [1,2,3]:
                        e=s+2
                        for route,P in [('direct',kernels[s,e]),('two-step',kernels[s,s+1]@kernels[s+1,e])]:
                            for r in held:
                                N=r['pairs'].get(f'{s}-{e}')
                                if not N: continue
                                n=len(N);y=sum(N);p=P[n];extinct=y==0
                                brier=(p[0]-extinct)**2;crps=np.sum((p.cumsum()-(grid>=y))**2)
                                rows.append([plate,fit,method,route,fold,s*12,r['unit'],n,y,float(brier),float(crps),float(p[0]),float(p@grid),float(p[-1])])
                                distributions.append(p)
    cols='plate fit method route fold start family n y brier crps risk mean tail'.split()
    df=pd.DataFrame(rows,columns=cols);df['extinct']=df.y.eq(0).astype(float)
    df.to_csv('external-predictions.tsv',sep='\t',index=False)
    np.savez_compressed('external-forecasts.npz',prob=np.asarray(distributions))
    score={}
    for (plate,fit,route),data in df.groupby(['plate','fit','route']):
        for subset,sub in [('all',data),('multiple',data[data.n.ge(2)])]:
            points=sub.groupby(['method','fold','start'])[['brier','crps','risk','extinct','tail']].mean()
            key='/'.join([plate,fit,route,subset])
            score[key]=points.groupby('method').mean().T.to_dict()
            if subset=='all':
                score[key+'_stage']=points.groupby(['method','start']).mean().reset_index().to_dict('records')
    return {'source':details,'scores':score,'forecasts':len(df),'families':df.family.nunique()}

if __name__=='__main__':
    Path('external.json').write_text(json.dumps(evaluate(),indent=2))

