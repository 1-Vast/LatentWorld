"""Score separate molecular replicas and the twelve genuinely measured functional pairs."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy import stats

def corr(a,b,sp=False):
    if np.std(a)<1e-12 or np.std(b)<1e-12:return None
    return float(stats.spearmanr(a,b).statistic if sp else stats.pearsonr(a,b).statistic)

def scores(y,p):
    return {'rmse':float(np.sqrt(np.mean((y-p)**2))),'mae':float(np.mean(np.abs(y-p))),'r':corr(y,p),'spearman':corr(y,p,True),'sign':float(np.mean((y>0)==(p>0)))}

def rna(d,forecasts):
    out={};y=d['y']
    for name in forecasts.files:
        if name.startswith('functional/'):continue
        pred=forecasts[name]
        # Per-drug-pair centering across each panel removes any common vehicle offset.
        y0=y-y.mean(1,keepdims=True);p0=pred-pred.mean(1,keepdims=True)
        rep=np.sqrt(((pred-y)**2).mean((1,2)));pair=np.sqrt(((pred-y)**2).mean(-1)).mean(0)
        yc=y0.reshape((3,-1));pc=p0.reshape((3,-1))
        out[name]={'rmse':float(np.sqrt(np.mean((pred-y)**2))),'mean_pair_rmse':float(pair.mean()),'by_run':rep.tolist(),'centered_rmse':float(np.sqrt(np.mean((p0-y0)**2))),'centered_r_by_run':[corr(a,b) for a,b in zip(yc,pc)]}
    return out

def krr(a,b,truth):
    center=a.mean(0);x=a-center;w=b-center
    scale=np.mean(np.sum(x*x,axis=1))
    K=x@x.T/max(scale,1e-10);Q=w@x.T/max(scale,1e-10)
    return truth.mean()+Q@np.linalg.solve(K+np.eye(len(a)),truth-truth.mean())

def functional(d,q):
    idx=d['indices'];ys=d['gold'];pairs=d['pairs'][idx];truth=d['y'][:,idx].mean(0)
    m=d['m'].mean(0);a=m[pairs[:,0]];b=m[pairs[:,1]];s=a+b
    cosine=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    base={'similarity':cosine[:,None],'single_direct':np.c_[s,np.abs(a-b)],'predicted_kernel':q['drug/kernel'][:,idx].mean(0),'predicted_interaction':q['drug/interaction'][:,idx].mean(0),'predicted_minus_singles':q['drug/kernel'][:,idx].mean(0)-s,'measured_RNA':truth,'measured_minus_singles':truth-s}
    gathered={};accuracy={}
    selected_drugs=np.unique(pairs)
    folds={'each_pair':[(i,np.arange(len(ys))==i) for i in range(len(ys))],
           'each_ingredient':[(i,(pairs==i).any(1)) for i in selected_drugs]}
    for tag,splits in folds.items():
        per={k:np.zeros(len(ys)) for k in list(base)+['mean']};cnt=np.zeros(len(ys));menu=[]
        for held,test in splits:
            tr=~test;cnt[test]+=1
            dummy=np.full(test.sum(),ys[tr].mean());per['mean'][test]+=dummy
            f={}
            for k,x in base.items():
                single=x[test]
                if tag=='each_ingredient' and k.startswith('predicted'):
                    net='interaction' if k=='predicted_interaction' else 'kernel'
                    single=q['functional/'+net][:,held,test].mean(0)
                    if k=='predicted_minus_singles':single=single-s[test]
                pred=krr(x[tr],single,ys[tr]);per[k][test]+=pred;f[k]=pred
            if tag=='each_ingredient':
                z=ys[test];menu.append({k:float(z.max()-z[np.argmax(v)]) for k,v in f.items()})
        per={k:v/cnt for k,v in per.items()};assert np.all(cnt==(2 if tag=='each_ingredient' else 1))
        gathered[tag]={k:scores(ys,v) for k,v in per.items()}
        if menu:
            for k in base:gathered[tag][k]['mean_regret_in_7_overlapping_menus']=float(np.mean([v[k] for v in menu]))
        accuracy[tag]=per
    keep=np.array([set(k)!= {'razoxane','trametinib'} for k in d['names'][idx]])
    published=d['author'];r=stats.pearsonr(published,ys)
    trace={'true_pairs':len(ys),'true_positive':int((ys>0).sum()),'true_negative':int((ys<0).sum()),'measured':ys.tolist(),'author':published.tolist(),'author_pearson_r':float(r.statistic),'author_p':float(r.pvalue),'author_r_without_razoxane_trametinib':corr(ys[keep],published[keep]),'author_direction':float(np.mean((ys>0)==(published>0))),'raw_single_rna_cosine_r':corr(ys,cosine),'cv':gathered}
    return trace,accuracy

def main(folder):
    d=np.load('panel.npz');q=np.load(folder+'/forecast.npz')
    state=rna(d,q);fun,acc=functional(d,q)
    out=Path(folder);(out/'rna.json').write_text(json.dumps(state,indent=2));(out/'function.json').write_text(json.dumps(fun,indent=2))
    np.savez_compressed(out/'functional-predictions.npz',**{k+'/'+j:v for k,z in acc.items() for j,v in z.items()})
if __name__=='__main__':main(sys.argv[1])

