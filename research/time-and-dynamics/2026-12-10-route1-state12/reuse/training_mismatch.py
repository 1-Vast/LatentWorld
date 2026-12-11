"""Can the shared decay direction be learned after destroying the matched residuals?"""
import json, sys
from pathlib import Path
import numpy as np
from reuse import RATES, balance, get_ref, load, metric, mu, windows

def main(formal,external,folder):
    folder=Path(folder);w=np.load(folder/'weights.npz')
    a=load(formal,w['panel'],w['readout']);b=load(external,w['panel'],w['readout'])
    ref={};blocks=[];rng=np.random.default_rng(515)
    for cohort in ('Cuomo','Jerber'):
        tr=(a['background_id']==cohort)&(a['split']=='train')
        ref[cohort]=get_ref(a,tr)
        i=np.flatnonzero(tr);t=a['source_time_hours'][i];h=a['elapsed_hours'][i]
        x=a['source'][i]-mu(ref[cohort],t)
        y=a['target'][i]-mu(ref[cohort],t+h)
        g=a['group_id'][i]
        for stage in np.unique(t):
            sel=t==stage
            assert len(np.unique(h[sel]))==1
            blocks.append((x[sel],y[sel],g[sel],int(h[sel][0]),balance(g)[sel]))
    all_rates=[]
    for run in range(101):
        loss=np.zeros((len(RATES),32))
        for x,y,g,h,wgt in blocks:
            if run:
                index=np.array([rng.choice(np.where(g!=gg)[0]) for gg in g])
                y=y[index]
            r=np.exp(-RATES*h)[:,None];xx=wgt@(x*x).reshape(-1,32,5).mean(2);xy=wgt@(x*y).reshape(-1,32,5).mean(2)
            loss+=r*r*xx-2*r*xy
        all_rates.append(RATES[loss.argmin(0)])
    np.testing.assert_array_equal(all_rates[0],w['rates'][::5])
    full={};summary={}
    for src in ('Cuomo','Jerber','HUES8'):
        data=b if src=='HUES8' else a;cohort='Cuomo' if src=='HUES8' else src
        for depth in (1,2,3):
            ps=windows(data,depth);p=ps[(data['split'][ps[:,0]]=='test') & ((data['background_id'][ps[:,0]]==src) if src!='HUES8' else True)]
            if not len(p):continue
            i,j=p[:,0],p[:,-1];x=data['source'][i];t=data['source_time_hours'][i];h=data['elapsed_hours'][p].sum(1);g=data['group_id'][i];key=f'{src}_{depth}';s=[];pred=[]
            for rate in all_rates:
                v=mu(ref[cohort],t+h)+np.exp(-h[:,None]*np.repeat(rate,5))*(x-mu(ref[cohort],t))
                s.append(metric(v,data['target'][j],g)['mean']);pred.append(v)
            full[key]=np.stack(pred);alt=np.array(s[1:]);summary[key]={'actual':s[0],'random_median':float(np.median(alt)),'range':np.quantile(alt,[.05,.95]).tolist(),'mismatched_le_actual':int((alt<=s[0]).sum())}
    np.savez_compressed(folder/'training_mismatch_predictions.npz',**full,rates=all_rates)
    (folder/'training_mismatch.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':main(*sys.argv[1:])
