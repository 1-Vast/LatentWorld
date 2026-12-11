import itertools, json
from pathlib import Path

import numpy as np
from scipy.special import erf
from scipy.stats import pearsonr
from model import GRIDS, Study
from prepare import read_gold


def roc_auc_score(label, score):
    score=np.array(score)
    diff=score[label,None]-score[~label][None,:]
    return np.mean((diff>0)+.5*(diff==0))


def average_precision_score(label, score):
    score=np.array(score)
    numerator=0.
    for value in np.unique(score[label]):
        above=score>=value
        numerator+=np.sum(label & (score==value))*np.mean(label[above])
    return numerator/np.sum(label)


def run():
    data=np.load('expression-gold.npz')
    names,y,sem,copy_diff=read_gold()
    assert np.allclose(y,data['y'],equal_nan=True)
    rr,cc=np.triu_indices(14,1)
    pos=y[rr,cc]>2*sem[rr,cc]
    neg=y[rr,cc]<-2*sem[rr,cc]
    assert (pos.sum(),neg.sum())==(16,36)
    audit={'gold_positive':int(pos.sum()),'gold_negative':int(neg.sum()),'gold_copy_abs_diff':float(copy_diff)}
    for dose in ['low','averaged']:
        x=data[dose]
        raw=np.load('predictions-'+dose+'.npz')
        saved=json.loads(Path('results-'+dose+'.json').read_text())
        records={}; gaps=[]; bounds=[]; eps=0.; n_observed=0
        for m,s in saved['utility'].items():
            p=raw[m]
            regret=[]
            for anchor in range(14):
                pool=[j for j in range(14) if j!=anchor]
                scores=[p[anchor,j] for j in pool]
                chosen=[j for j in pool if abs(p[anchor,j]-max(scores))<1e-10]
                regret.append(max(y[anchor,j] for j in pool)-np.mean(y[anchor,chosen]))
            gaps.append(abs(np.mean(regret)-s['regret']))
            v=(p[rr,cc]+p[cc,rr])/2
            dy=y[rr,cc]; se=sem[rr,cc]
            # Probability of an accurate ordering in every unordered pair contrast.
            pc=[]
            for i,j in itertools.combinations(range(len(dy)),2):
                q=(1+erf((dy[i]-dy[j])/np.hypot(se[i],se[j])))/2
                pc.append(q if v[i]>v[j] else (1-q if v[i]<v[j] else .5))
            bounds.append(abs(np.mean(pc)-s['pc_index']))
            records[m]=dict(auc=float(roc_auc_score(pos,v)),ap=float(average_precision_score(pos,v)))
        earliest,late=x[:,0],x[:,2]
        for title,z in [('observed_24h',late),('6h',earliest)]:
            vals=[]
            for a,b in zip(rr,cc):
                g=np.union1d(np.argsort(abs(z[a]))[-100:],np.argsort(abs(z[b]))[-100:])
                vals.append(pearsonr(z[a,g],z[b,g]).statistic)
            records[title+'_top100']=dict(auc=float(roc_auc_score(pos,vals)),ap=float(average_precision_score(pos,vals)))
        diffs={}
        for other in ['early','direct_time','skip','swapped','common']:
            r0=np.array([a['regret'] for a in saved['utility']['open']['anchor']])
            r1=np.array([a['regret'] for a in saved['utility'][other]['anchor']])
            changes=[names[h] for h in range(14) if saved['utility']['open']['anchor'][h]['chosen']!=saved['utility'][other]['anchor'][h]['chosen']]
            diffs[other]=dict(favorable=int(np.sum(r0<r1-1e-9)),worse=int(np.sum(r0>r1+1e-9)),equal=int(np.sum(abs(r0-r1)<=1e-9)),changed=changes)
        for h in range(14):
            train=tuple(i for i in range(14) if i!=h)
            altered_y=y.copy();altered_y[h,:]=altered_y[:,h]=777.+h
            altered_x=x.copy();altered_x[h,1:]=987.+h
            model=Study(altered_x,altered_y)
            for mode in ['early','direct_time','open']:
                k=model.choose(train,mode)
                assert list(GRIDS[k])==saved['selected'][str(h)][mode]
                alt=model.predictions(train,h,mode,mode=='open')[k]
                trials={mode:alt[0]}
                if mode=='open':
                    trials.update(skip=alt[1],swapped=alt[2:].mean(axis=0))
                for name,vec in trials.items():
                    n_observed+=len(vec)
                    eps=max(eps,float(np.max(abs(raw[name][h,list(train)]-vec))))
            model.predictions.cache_clear()
            model.time.cache_clear()
        audit[dose]=dict(independent_regret_difference=max(gaps),independent_pc_difference=max(bounds),held_label_and_late_rna_changes=eps,protected_checks=n_observed,comparisons=diffs,binary_synergy=records,rna_open_better_than_direct=sum(a<b for a,b in zip(saved['rna']['shared_time'],saved['rna']['direct'])))
        assert eps==0. and max(gaps)<1e-10 and max(bounds)<1e-10
    Path('verification.json').write_text(json.dumps(audit,indent=2))
    for dose in ['low','averaged']:
        print(dose,audit[dose]['protected_checks'],audit[dose]['held_label_and_late_rna_changes'],audit[dose]['comparisons'],audit[dose]['rna_open_better_than_direct'])


if __name__=='__main__':
    run()

