"""Attribution controls, valid quantile decoding, and a censored-calendar forecast."""
from pathlib import Path
import json, sys
import numpy as np
from reuse import balance, from_errors, get_ref, load, metric, mu, windows
from reuse import RATES

def encode(q):
    q=q.reshape(-1,32,5)
    width=np.diff(q,axis=-1,prepend=np.zeros((*q.shape[:-1],1)))
    return np.sqrt(np.maximum(0,width)).reshape(-1,160)

def decode(u):
    return np.cumsum(u.reshape(-1,32,5)**2,axis=-1).reshape(-1,160)

def extrap(ref,t,linear):
    result=mu(ref,t)
    if linear:
        times,curve=ref
        result+=np.maximum(t-times[-1],0)[:,None]*(curve[-1]-curve[-2])/(times[-1]-times[-2])
    return result

def main(formal,external,output):
    out=Path(output)
    w=np.load(out/'weights.npz')
    raw=load(formal,w['panel'],w['readout'])
    external=load(external,w['panel'],w['readout'])
    summaries={};predictions={}
    for chart in ('raw','root_gaps'):
        a={**raw}; b={**external}
        if chart=='root_gaps':
            for z in (a,b):
                for k in ('source','target'):z[k]=encode(z[k])
        for cut in (False,True):
            fit=(a['split']=='train').copy()
            if cut:
                for cohort in ('Cuomo','Jerber'):
                    within=a['background_id']==cohort
                    fit&=~(within&(a['source_time_hours']==a['source_time_hours'][fit&within].max()))
            refs={}; losses=np.zeros((len(RATES),32))
            for cohort in ('Cuomo','Jerber'):
                tr=fit&(a['background_id']==cohort)
                ref=get_ref(a,tr);refs[cohort]=ref
                t,h=a['source_time_hours'][tr],a['elapsed_hours'][tr]
                start=a['source'][tr]-mu(ref,t); end=a['target'][tr]-mu(ref,t+h)
                for k,r in enumerate(RATES):
                    losses[k]+=balance(a['group_id'][tr])@((end-start*np.exp(-r*h[:,None]))**2).reshape(-1,32,5).mean(2)
            gene_rates=RATES[losses.argmin(0)];single=RATES[losses.mean(1).argmin()]
            for cohort in ('Cuomo','Jerber','HUES8'):
                if cut and cohort=='HUES8':continue
                r=refs['Cuomo' if cohort=='HUES8' else cohort];q=b if cohort=='HUES8' else a
                for d in (1,2,3):
                    ps=windows(q,d); ids=q['split'][ps[:,0]]=='test'
                    if q is a:ids&=q['background_id'][ps[:,0]]==cohort
                    ps=ps[ids]
                    if cut:ps=ps[q['source_time_hours'][ps[:,-1]]+q['elapsed_hours'][ps[:,-1]]>r[0][-1]]
                    if not len(ps): continue
                    i,j=ps[:,0],ps[:,-1]; t=q['source_time_hours'][i];h=q['elapsed_hours'][ps].sum(1)
                    obs=external if cohort=='HUES8' else raw
                    for linear in ([False,True] if cut else [False]):
                        k=f'{chart}/{cohort}/{d}/'+('fit' if not cut else 'censored_'+('linear' if linear else 'flat'))
                        scores={};summaries[k]=scores
                        dev=q['source'][i]-extrap(r,t,linear)
                        for name,delta in [('stage_reference',0.),('common_increment',dev),('uniform_rate',dev*np.exp(-h[:,None]*single)),('per_gene',dev*np.exp(-h[:,None]*np.repeat(gene_rates,5))),('identity',None)]:
                            p=q['source'][i] if delta is None else extrap(r,t+h,linear)+delta
                            if chart=='root_gaps':p=decode(p)
                            scores[name]=metric(p,obs['target'][j],q['group_id'][i])
                            predictions[k+'/'+name]=p
                        scores['windows']=len(ps)
    (out/'audit.json').write_text(json.dumps(summaries,indent=1))
    np.savez_compressed(out/'audit_predictions.npz',**predictions)

if __name__=='__main__':main(*sys.argv[1:])
