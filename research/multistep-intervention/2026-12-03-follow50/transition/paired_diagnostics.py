from study import *
from collections import defaultdict
raw=np.load('rawcheck.npz')['y']
D={}
BR=np.random.default_rng(88)
rows={};keys=['open','swap_rep','directopen','v0open','swapped','carry','restart','common','straight']
deall=[]
for fold in ['fixed']+[f'fold{k}' for k in range(5)]:
    p=np.load(f'{fold}/test.npz');i,j=f['pairs'][p['pi']].T;ix=p['mate']
    row={};acc={}
    for k in keys:
        v=p[k];acc[k]={str(g):float(np.sqrt(np.mean((v[ix&(drug[j]==g)]-raw[j[ix&(drug[j]==g)]])**2))) for g in set(drug[j[ix]])}
    dd=np.array([acc['open'][g]-acc['swap_rep'][g] for g in acc['open']])
    dist=dd[BR.integers(len(dd),size=(4000,len(dd)))].mean(1)
    row.update(n=int(ix.sum()),n_drugs=len(dd),per_drug=acc,mean={k:float(np.mean(list(v.values()))) for k,v in acc.items()},delta=float(dd.mean()),ci=np.quantile(dist,[.025,.975]).tolist(),wins=int((dd<0).sum()),
               middle_rmse=float(np.mean(np.square(raw[i]-p['mid']))**.5))
    rows[fold]=row
    if fold!='fixed':deall.extend(dd)
dd=np.array(deall);ci=np.quantile(dd[BR.integers(len(dd),size=(4000,len(dd)))].mean(1),[.025,.975])
v=dict(folds=rows,overall_drug_difference=dict(mean=float(dd.mean()),ci=ci.tolist(),wins=int((dd<0).sum()),
               drugs=len(dd),n=sum(v['n'] for k,v in rows.items() if k!='fixed'),
               means={q:float(np.mean([v for k,r in rows.items() if k!='fixed' for v in r['per_drug'][q].values()])) for q in keys}))
savej('matched-replicate.json',v)
r=json.load(open('summary.json'))
for arg in ['open','directopen','v0open','swapped','restart','common']:
    print(arg,np.mean([k['models'][arg]['rmse'] for tag,k in r['within_history'].items() if tag.startswith('fold')]))
print(v['overall_drug_difference'])
