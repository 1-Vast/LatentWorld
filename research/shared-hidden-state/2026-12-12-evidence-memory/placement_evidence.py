"""Read-only audit of frozen responses and summaries. Never fit or call a predictor."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

import gram_score
from gram_inputs import load,waiting
from sources import sha,write


E=Path('evidence')
HASH={}


def read(name):
    p=E/name
    HASH[name]=sha(p)
    if p.suffix=='.json':
        return json.loads(p.read_text())
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def historical():
    controls=('tuned_direct','direct','half','v_half')
    result={}
    for tag in ('knew','ktransfer'):
        raw={(r['study'],r['method']):r for r in read(tag+'.csv') if r['condition']=='paired'}
        ratios={k:[] for k in controls}
        rows={}
        for r in read(tag+'_paired.csv'):
            k,s=r['control'],r['study']
            if r['condition']!='paired' or k not in controls or r['model']!='memory':
                continue
            for key in ('memory',k):
                v=raw[s,key]
                assert (v['n_people'],v['n_rows'])==(r['units'],r['rows'])
            gain=100*(1-float(raw[s,'memory']['rmse'])/float(raw[s,k]['rmse']))
            assert abs(gain-float(r['improvement_pct']))<1.e-9
            ratios[k].append(gain)
            rows[s]=int(r['units']),int(r['rows'])
        result[tag]=dict(macro={k:mean(v) for k,v in ratios.items()},study=rows,
                         totals=[sum(x) for x in zip(*rows.values())])
    assert result['knew']['totals']==[55,433] and result['ktransfer']['totals']==[123,1183]
    fam={}
    for r in read('ktransfer_summary.csv'):
        k=r['control']
        if r['condition']=='paired' and r['model']=='memory' and k in controls:
            assert abs(result['ktransfer']['macro'][k]-float(r['macro_pct']))<1.e-9
            fam[k]=float(r['family_pct'])
    result['ktransfer']['families']=fam
    for key in ('new_clock','dev_test_transfer'):
        check=read('half_'+key+'_checks.json')
        assert max(check['maximum_errors'].values())<1.e-11 and check['fallback_tasks']==0
        result[key]=dict(cases=check['cases'],compiled=check['maximum_errors']['compiled'])
    table=read('half_new_clock_paired.csv')
    result['half']={k:mean(float(r['improvement_pct']) for r in table if
        (r['role'],r['axis'],r['condition'],r['comparator'])==('new','wide','paired',k))
        for k in ('D1','D_half','kernel_linear_smooth','kernel_nonlinear_point','local_D1_average')}
    return result


def scale():
    rows=read('scale_scores.csv')
    wanted=dict(TSP10=['masked_decode'],atlas9_test=['masked_decode','training_mean'],
                Jerber_h2=['open','common_shift','swap_shift','raw_panel_direct'],
                A_inherit=['native_generated','endpoint_ridge_absolute'],
                B_after_B_inherit=['open','swap_shift','direct72','path_ridge_absolute'])
    out={}
    for task,methods in wanted.items():
        for method in methods:
            for budget in ['small','atlas']:
                tests={r['seed']:float(r['rmse']) for r in rows if
                       (r['task'],r['method'],r['units'],r['regime'])==(task,method,'raw_log1p_CP10k',budget)}
                assert set(tests)=={'61','419','2053'}
                out.setdefault(task+'/'+method,{})[budget]=mean(tests.values())
    return out


def menus(masked,restart):
    """Gather stored folds, restore reported offsets and re-score physical delayed menus."""
    key='measured' if restart else 'single'
    gram_score.OUT=Path('studies/dose' if masked else 'studies/gram')
    data=waiting(load('early'),(0,),restart=restart)
    for j in range(7):
        p=gram_score.OUT/(key+str(j)+'.npz')
        HASH[str(p)]=sha(p)
    all_pred=gram_score.gather(key,len(data['x']))
    labels='gram_masked_scores.csv' if masked else 'gram_scores.csv'
    expected={r['method']:r for r in read(labels) if r['task']==key}
    idx=data['arm']==1
    assert idx.sum()==47*6
    for k in ('set','line'):
        assert np.all(data[k][idx].reshape(47,6)==data[k][idx].reshape(47,6)[:,0:1])
    assert np.all(data['a'][idx].reshape(47,6)==np.arange(6))
    line=data['line'][idx][::6]
    def balanced(v):
        return float(mean(float(v[line==i].mean()) for i in np.unique(line)))
    def rmse(v):
        return np.sqrt(balanced(v*v))
    def split(y):
        raw=(y[idx,:,0]+data['offset'][idx,None,0]).reshape(47,6,-1)
        return raw[:,:,0 if restart else 3],raw[:,1:,-1]-raw[:,:1,-1]
    mid,y=split(data['y'])
    i,j=np.triu_indices(5,1)
    dy=y[:,i]-y[:,j]
    ref=all_pred['gram'].mean(0)
    _,orig=split(ref)
    methods=['gram','direct','off','drop','swap','common','additive']
    out=[]
    for name in methods+['half_gram_direct']:
        forecast=all_pred[name].mean(0) if name in methods else .5*(ref+all_pred['direct'].mean(0))
        middle,p=split(forecast)
        diff=p[:,i]-p[:,j]
        agree=(np.sign(diff)*np.sign(dy)+1.)*.5
        winners=np.isclose(p,p.min(1,keepdims=True),atol=1.e-10,rtol=0.)
        best=np.isclose(y,y.min(1,keepdims=True),atol=1.e-10,rtol=0.)
        regret=((y-y.min(1,keepdims=True))*winners).sum(1)/winners.sum(1)
        row=dict(dose='masked' if masked else 'given',budget='restart' if restart else 'blind',
                 method=name,sets=len(y),lines=len(np.unique(line)),cut=rmse(middle-mid),
                 rmse=rmse(y-p),pair_rmse=rmse(diff-dy),agreement=balanced(agree),
                 regret=balanced(regret),win=balanced((winners*best).sum(1)/winners.sum(1)),
                 switches=int(sum(orig.argmin(1)!=p.argmin(1))),tied=int(sum(winners.sum(1)>1)),
                 changed_pairs=int(sum((np.sign(diff)!=np.sign(orig[:,i]-orig[:,j])).ravel())))
        if name in methods:
            for metric in ('cut','rmse','regret','win'):
                assert abs(float(expected[name][metric])-row[metric])<1.e-10
            assert abs(row['pair_rmse']-np.sqrt(2.5)*float(expected[name]['center']))<1.e-10
        out.append(row)
    if not restart:
        assert out[2]['method']=='off' and out[2]['switches']==0
    return out


def audit():
    r=read('gram_check.json')
    assert r['errors']['short_agreement']<1.e-14 and abs(np.diff(r['third'])[0])>.001
    ekar=read('ekar_cut.csv')
    old=[float(row['observed_difference']) for row in ekar if
         (row['prefix_steps'],row['method'],row['target'],row['hours'])==('2','rollout','change','4')]
    assert len(old)==6 and max(old)<0.
    menu=read('placement_menu.json')
    assert menu['four_way']==9 and menu['eligible_wells']==63
    assert all((r['fit'],r['test'])==(36,21) for r in menu['folds'])
    scores=menus(False,False)+menus(False,True)+menus(True,False)
    with (E/'placement_decisions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(scores)
    write(E/'placement_evidence.json',dict(rna=historical(),pretraining=scale(),
           previous_ekar_observed_change_range=[min(old),max(old)],
           assigned_records=sum(i['records'] for i in menu['menu']),sha256=HASH))


if __name__=='__main__':
    audit()
