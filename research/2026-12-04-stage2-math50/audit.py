"""Independent scoring from frozen predictions using clone- and menu-level accounting."""
from itertools import permutations,product
import hashlib,json
import numpy as np
from scipy.special import gammaln
from design import write
from experiment import OUT

def hm(y,p):
    i,j=np.triu_indices(len(y),1)
    d=y[i]-y[j];q=p[i]-p[j]
    u=np.isclose(p,p.max(),atol=1e-9,rtol=0)
    return np.array([y.max()-y[u].mean(),np.where(abs(q)<1e-9,abs(d)/2,np.where(d*q<0,abs(d),0)).mean(),np.mean((q-d)**2)])
def functional():
    a=np.load(OUT/'Busch.npz');y=a['truth'];pr=a['protocol'];ii=np.arange(len(y));group=[ii[pr==v] for v in np.unique(pr)]
    scores={}
    for method in ['common','direct','measured','forecast','zero','measured_swap','forecast_swap']:
        swap=method.endswith('_swap');p=a[method.split('_')[0]];values=[]
        for i in ii:
            js=ii[(pr==pr[i])&(ii!=i)] if swap else [i]
            values.append(np.mean([hm(y[i],p[j]) for j in js],0))
        v=np.mean(values,0)
        scores[method]=dict(regret=v[0],two=v[1],pooled_branch_rmse=float(np.sqrt(v[2])))
    perms=[]
    for part in product(*(permutations(g) for g in group)):
        order=ii.copy()
        for g,idx in zip(group,part):order[g]=idx
        perms.append(np.mean([hm(y[i],a['measured'][j]) for i,j in zip(ii,order)],0))
    exact=np.mean(np.array(perms)<=np.mean([hm(t,p) for t,p in zip(y,a['measured'])],0)+1e-10,0)
    maxswap=max(np.max(np.abs(a['forecast'][g]-a['forecast'][g][0])) for g in group)
    return dict(metrics=scores,identity_permutation_included=len(perms),lower_tail_exact=exact.tolist(),max_forecast_distance_within=float(maxswap))
def main():
    conf=json.load(open('confirmation.json')); check=[]
    allscores=0;truth_ids={}
    for key,row in conf['composition'].items():
        p=np.load(OUT/(key+'.npz')); y=p['truth'];truth_ids[key]=set(p['ids'].tolist())
        for name,s in row['rmse'].items():
            v=sum(sum((z-x)**2) for z,x in zip(y,p[name]))/(len(y)*y.shape[1])
            check.append(abs(v**.5-s));allscores+=1
        for name in ['common','direct','interaction']:
            assert np.max(abs(p[name].sum(1)))<1e-9 and (abs(p[name]).sum(1)<=2+1e-9).all()
        assert abs((row['gain']-2*row['inner_product']+row['correction_energy']))<1e-10
    drug=functional();count=np.load(OUT/'count.npz');p=count['mean'];c=count['counts'];n=c.sum(1)
    score_diff={}
    for name in ['multinomial','global','source']:
        k=None if name=='multinomial' else count[name+'_k']
        fit=[]
        for j,nn in enumerate(n):
            v=sum(gammaln(c[j]+1))-gammaln(nn+1)
            if k is None:v-=np.dot(c[j],np.log(p[j]))
            else:
                v+=np.log(k[j]+np.arange(nn)).sum()
                for i in np.flatnonzero(c[j]):v-=np.log(k[j]*p[j,i]+np.arange(c[j,i])).sum()
            fit.append(v)
        score_diff[name]=float(np.max(abs(np.array(fit)-count[name+'_nll'])))
    one=np.max(abs(count['global_nll'][n==1]-count['source_nll'][n==1]))
    p=np.load(OUT/'atac.npz'); assert np.max(abs(p['selected'].sum(1)-1))<1e-10
    assert max(check)<1e-12 and max(score_diff.values())<1e-7 and one<1e-8
    write('audit.json',dict(RMSE_checks=allscores,max_rmse_error=max(check),count_logscore_max_error=score_diff,single_cell_dispersion_score_diff=float(one),
        day6_unique_held=len(set.union(*truth_ids.values())),day6_pair_overlap={a+' / '+b:len(truth_ids[a]&truth_ids[b]) for a in truth_ids for b in truth_ids if a<b},Busch=drug))
if __name__=='__main__':main()

