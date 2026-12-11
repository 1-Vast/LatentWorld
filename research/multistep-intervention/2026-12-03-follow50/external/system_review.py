"""Independent ranking audit and fixed-weight prefix duration sensitivity. No model selection."""
import csv, json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path('../system').resolve()))
import torch
from world import S, GROUP, System, xy, evaluate
def sign(x):return np.where(abs(x)<1e-8,0,np.sign(x))
def mscore(ids,p):
    by={}
    for j,i in enumerate(ids):
        rows=[]
        for g in GROUP:
            if g['i']!=i or g['f']!=1:continue
            k=g['actions'];v=np.array(g['u']);z=p[j,1,k];best=abs(z-z.max())<=1e-8
            a,b=np.triu_indices(len(z),1);dif=v[a]-v[b];good=abs(dif)>1e-10
            pair=np.mean((1+sign(z[a]-z[b])[good]*np.sign(dif[good]))/2) if good.any() else np.nan
            rows.append((v.max()-v[best].mean(),(abs(v[best]-v.max())<=1e-9).mean(),pair))
        by[int(i)]=np.nanmean(rows,axis=0)
    return by
def run():
    torch.set_num_threads(1); results=defaultdict(dict);choices=defaultdict(dict);rc=[];folds=[];baseline_gap=0.
    scores_gap=0.;archived=dict()
    for fold in range(3):
        for kind in ['open','direct']:
            folder=Path('../system')/f'{fold}-{kind}'
            lock=json.load(open(folder/'lock.json'));docs=json.load(open(folder/'test.json'))
            train,test=lock['train'],lock['held'];assert not(set(train)&set(test)) and sorted(train+test)==list(range(6))
            folds.append([fold,kind,train,test])
            for key in ['full-37','full-89','rna-37','random-37','v0-37']:
                d=np.load(folder/(key+'.npz')); assert list(d['ids'])==test
                for field in ['pred','skip','swap','restart','common','unchanged']:
                    z=mscore(test,d[field])
                    for i,v in z.items():
                        e=docs[key][field][str(i)]; scores_gap=max(scores_gap,np.max(np.abs(v-[e['regret'],e['hit'],e['pair']])))
                        if field=='restart' and not np.isfinite(S['obs_panel'][i,2]).all():continue
                        results[kind+'-'+key+'-'+field][i]=v
                    for j,i in enumerate(test):
                        for gn,g in enumerate(GROUP):
                            if g['f']==1 and g['i']==i:
                                zz=d[field][j,1,g['actions']];kk=tuple(np.flatnonzero(max(zz)-zz<=1e-8))
                                choices[kind+'-'+key+'-'+field][gn]=kk
                if kind=='direct' or not key.startswith('full'):continue
                c=lock['config']; pp=xy(train,c,'full'); model=System(17,c)
                w=torch.load(folder/(key+'.pt'),weights_only=True)
                model.native.transition.load_state_dict(w['transition'])
                model.ctx.load_state_dict(w['context']);model.basis.load_state_dict(w['basis']);model.read.load_state_dict(w['read']);model.drug.data.copy_(w['drug'])
                model.eval()
                with torch.no_grad():
                    x=pp['x'];path=model.path(x,pp['days'],False);ref=(x[train].mean(0),path[train,1].mean(0));zt=x[test]
                    acute=model.rstep(zt,torch.full((len(test),),24.),1,1,False)
                    for day in [10,14,21]:
                        middle=model.rstep(acute,torch.full((len(test),),(day-1)*24.),2,2,False)
                        pred=model.functional(zt,middle,ref,pp['base'],pp['u_scale']).numpy()
                        if day==21:baseline_gap=max(baseline_gap,float(abs(pred-d['pred']).max()))
                        if day!=21:rc.append(dict(fold=fold,seed=key,query_day=day,max_response_shift=float(np.max(abs(pred-d['pred']))),max_shift_1=float(np.max(abs(pred[:,0]-d['pred'][:,0])))))
                        cat='assumed-first-day'+str(day)+'-'+key
                        for i,v in mscore(test,pred).items():results[cat][i]=v
                        for j,i in enumerate(test):
                            for gn,g in enumerate(GROUP):
                                if g['f']==1 and g['i']==i:
                                    zz=pred[j,1,g['actions']];choices[cat][gn]=tuple(np.flatnonzero(max(zz)-zz<=1e-8))
    assert scores_gap<1e-10 and baseline_gap<1e-5
    macro={k:np.mean(list(v.values()),axis=0).tolist() for k,v in results.items()}
    count=lambda a,b:sum(v!=choices[b][k] for k,v in choices[a].items())
    changes={'format':'matched choice index sets within each eligible group','n_groups':len(choices['open-full-37-pred'])}
    for seed in [37,89]:
        k=f'open-full-{seed}-pred'
        for b in [f'direct-full-{seed}-pred',f'open-full-{seed}-swap',f'open-full-{seed}-skip',f'open-full-{seed}-common',f'assumed-first-day10-full-{seed}',f'assumed-first-day14-full-{seed}']:
            changes[k+' | '+b]=count(k,b)
    changes['open seed 37 vs 89']=count('open-full-37-pred','open-full-89-pred')
    changes['direct seed 37 vs 89']=count('direct-full-37-pred','direct-full-89-pred')
    out={'folds':folds,'confirmed_ranking_metric_max':float(scores_gap),'reload_pred_max':baseline_gap,'macro_regret_hit_pair':macro,'eligible_count':{k:len(v) for k,v in results.items()},'choice_set_changes':changes,'duration_stress':rc}
    Path('system_review.json').write_text(json.dumps(out,indent=2))
    print('gap',scores_gap,baseline_gap,'changes',changes)
    for k in ['open-full-37-pred','direct-full-37-pred','open-full-89-pred','direct-full-89-pred','open-full-37-common','open-full-37-restart','assumed-first-day10-full-37','assumed-first-day14-full-37','assumed-first-day10-full-89','assumed-first-day14-full-89']:print(k,macro[k])
if __name__=='__main__':run()
