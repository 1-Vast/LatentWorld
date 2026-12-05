import argparse, hashlib, json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from run import GRID, kernel, item
from bliss_select import truncated

VOCAB=Path('/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz')
MODES=('direct','direct_centered','additive','rank1')
ENDPOINTS=('S','G')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def split(folder):
    folder.mkdir(parents=True,exist_ok=True)
    src=np.load('data.npz'); old=json.loads(Path('join.json').read_text())['both_id']; all_ids=src['pats'].astype(str).tolist()
    i=[all_ids.index(p) for p in old]
    np.savez_compressed(folder/'development.npz',pats=old,y=src['y'][:,i],x=src['rna'][i],genes=src['genes'],vocab=np.load(VOCAB,allow_pickle=True)['genes'].astype(str))
    (folder/'cohorts.json').write_text(json.dumps({'old':old,'all_functional_ids':all_ids,'primary':'SBliss','post':src['chemo'].tolist(),'prime':src['epi'].tolist()},indent=2))


def center_scale(a,b):
    center=a.mean(axis=0); aa=a-center
    scale=max(float(np.sqrt(np.mean(np.sum(aa*aa,axis=1)))),1e-16)
    return aa/scale,(b-center)/scale


def feature_blocks(mean_train,disp_train,mean_test,disp_test,context):
    a,b=center_scale(mean_train,mean_test)
    if context=='mean':
        return a,b,None
    mu=mean_train.mean(axis=0);sd=disp_train.mean(axis=0)
    dif=mean_train-mu
    var=(dif*dif).sum(axis=0)
    slope=(dif*(disp_train-sd)).sum(axis=0)/(var+max(1e-10,float(.3*np.median(var[var>0])) if (var>0).any() else 1e-10))
    r=disp_train-(sd+dif*slope)
    t=disp_test-(sd+(mean_test-mu)*slope)
    r,t=center_scale(r,t)
    # Last nt*ntrain queries are wrong-donor dispersions combined with the correct mean.
    wrong=np.concatenate((np.repeat(b,len(r),axis=0),np.tile(r,(len(b),1))),axis=1)
    return np.concatenate((a,r),axis=1),np.concatenate((b,t),axis=1),wrong


def profiles(ty,a,b):
    base=np.nanmean(ty,axis=1)
    if not np.isfinite(base).all():
        raise ValueError('A training regimen has no measurements in the training fold')
    res=ty-base[:,None]
    rank_res=res-np.nanmean(res,axis=2,keepdims=True)
    def targets(y):
        return np.nan_to_num(y.transpose(1,0,2,3).reshape(y.shape[1],-1))
    label=np.concatenate((targets(res),targets(rank_res)),axis=1)
    allmode={m:[] for m in MODES}
    for kind in ['linear','rbf','common']:
        if kind!='common':
            k,c=kernel(a,b,kind)
            kc=k-k.mean(axis=0)[None,:]-k.mean(axis=1)[:,None]+k.mean()
            cc=c-k.mean(axis=0)[None,:]-c.mean(axis=1,keepdims=True)+k.mean()
        for lam in ([.03,.3,3.] if kind!='common' else [0.]):
            pred=(label.mean(axis=0)+cc@np.linalg.solve(kc+lam*np.eye(len(a)),label-label.mean(axis=0))) if kind!='common' else np.zeros((len(b),label.shape[1]))
            raw,ranked=pred.reshape(len(b),2,2,10,5).transpose(1,0,2,3,4)+base
            d=raw[:,1]-raw[:,0]
            add=d.mean(axis=1,keepdims=True)+d.mean(axis=2,keepdims=True)-d.mean(axis=(1,2),keepdims=True)
            for m,result in [('direct',raw),('direct_centered',ranked),('additive',add),('rank1',truncated(d,1))]:
                if m in ['additive','rank1']:
                    result=np.stack((raw[:,1]-result,raw[:,0]+result),axis=1)
                allmode[m].append(result)
    return {m:np.stack(v) for m,v in allmode.items()}


def dev_loss(sc,tr):
    full=np.isfinite(tr).all(axis=0)
    pool=np.flatnonzero(full)
    if not len(pool):pool=[j for j in range(5) if np.isfinite(tr[:,j]).any()]
    return np.array([np.mean([item(tr[:,j],sc[:,j])['regret'] for j in pool]),np.nanmean((sc-tr)**2)])


def tune(mean,disp,y,context):
    sums={m:np.zeros((7,2)) for m in MODES}
    for j in range(len(mean)):
        use=np.arange(len(mean))!=j
        a,b,_=feature_blocks(mean[use],disp[use],mean[j:j+1],disp[j:j+1],context)
        out=profiles(y[:,use],a,b)
        for m in MODES:
            for k in range(7):sums[m][k]+=dev_loss(out[m][k,0,0],y[0,j])
    return {m:min(range(7),key=lambda k:tuple(sums[m][k])) for m in MODES}


def load_input(filename,formal):
    pack=np.load(filename,allow_pickle=False)
    people=pack['patients'].astype(str);count=pack['n_cells'].astype(int)
    genes=[s.split('.')[0] for s in pack['genes'].astype(str).tolist()]
    if len(set(genes))!=len(genes):raise ValueError('Duplicate Ensembl gene identifiers')
    lookup={s:i for i,s in enumerate(genes)}; target=[s for s in formal if s in lookup]
    cols=[lookup[s] for s in target]
    m=pack['mean'].astype(float)[:,cols];v=pack['dispersion'].astype(float)[:,cols]
    if m.shape!=v.shape or not np.isfinite(m+v).all() or np.min(v)<0 or len(m)!=len(people) or np.min(count)<1:raise ValueError('Invalid baseline matrix')
    ids=sorted(set(people))
    return ids,np.array([m[people==p].mean(axis=0) for p in ids]),np.array([v[people==p].mean(axis=0) for p in ids]),target,{p:count[people==p].tolist() for p in ids}


def lock(filename,folder,output):
    output.mkdir(parents=True,exist_ok=True)
    hold_path=output/'locked.npz'
    if hold_path.exists():raise FileExistsError(hold_path)
    dev=np.load(folder/'development.npz');keys=json.loads((folder/'cohorts.json').read_text()); old=dev['pats'].astype(str).tolist()
    patients,mean,disp,genes,sizes=load_input(filename,dev['vocab'].astype(str))
    train=[s for s in old if s in patients]
    test=[s for s in keys['all_functional_ids'] if s in patients and s not in old]
    if not test:raise ValueError('No new, exact-ID, labeled study patients in baseline input')
    ext=[patients.index(s) for s in test]
    te,tv=mean[ext],disp[ext]
    if len(train)>=3:
        local=[patients.index(s) for s in train]; a,b=mean[local],disp[local]
        source='same_platform_sc'; variants=['mean','mean_dispersion']
    else:
        tg=dev['genes'].astype(str).tolist(); ax=[g for g in genes if g in set(tg)]
        te=rankdata(te[:,[genes.index(g) for g in ax]],axis=1)
        a=rankdata(dev['x'][:,[tg.index(g) for g in ax]],axis=1)
        train=old[:]; b=np.zeros_like(a);tv=np.zeros_like(te);genes=ax;variants=['mean'];source='PDX_relative_expression_ranks'
    y=dev['y'][:,[old.index(p) for p in train]]
    pred={};selected={}
    for variant in variants:
        k=tune(a,b,y,variant); selected[variant]=k
        train_feat,test_feat,swapped=feature_blocks(a,b,te,tv,variant)
        tt=np.concatenate((test_feat,swapped)) if swapped is not None else test_feat
        out=profiles(y,train_feat,tt)
        for m in MODES:
            result=out[m][k[m]]
            pred[variant+'_'+m]=result[:len(test)]
            if swapped is not None and m=='rank1':
                pred['mean_dispersion_swapped']=result[len(test):].reshape(len(test),len(train),2,10,5).mean(axis=1)
        pred['common']=out['direct'][-1,:len(test)]
        pred['common_rank1']=out['rank1'][-1,:len(test)]
    np.savez_compressed(hold_path,patients=test,**pred)
    receipt={'feature_source':source,'input_sha256':digest(filename),'dev_sha256':digest(folder/'development.npz'),'cohort_sha256':digest(folder/'cohorts.json'),'protocol_sha256':digest('SC-PROTOCOL.md'),'code_sha256':digest(__file__),'prediction_sha256':digest(hold_path),'development':train,'new_test':test,'all_measured_ids':patients,'genes':len(genes),'genes_sha256':hashlib.sha256('\n'.join(genes).encode()).hexdigest(),'n_cells_by_input_record':{p:sizes[p] for p in patients if p in test+train},'hyperparameters':selected,'grid':list(GRID)+[['common',0]]}
    (output/'locked.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:receipt[k] for k in ['feature_source','development','new_test','genes','prediction_sha256']},indent=2))


def score(folder,official):
    receipt=json.loads((folder/'locked.json').read_text());f=folder/'locked.npz'
    assert digest(f)==receipt['prediction_sha256']
    pp=np.load(f); src=np.load(official); src_names=src['pats'].astype(str).tolist(); test=pp['patients'].astype(str).tolist()
    assert test==receipt['new_test'] and not set(test)&set(receipt['development'])
    true=src['y'][:,[src_names.index(p) for p in test]].transpose(1,0,2,3)
    store={}
    for m in [k for k in pp.files if k!='patients']:
        v=pp[m];out={}
        for idx,endpoint in enumerate(ENDPOINTS):
            for full in [True,False]:
                rows={}
                for h,pat in enumerate(test):
                    records=[]
                    for c in range(5):
                        t=true[h,idx,:,c]
                        if full and not np.isfinite(t).all():continue
                        if not np.isfinite(t).any():continue
                        q=item(t,v[h,idx,:,c]);q['post']=str(src['chemo'][c])
                        records.append(q)
                    if records:rows[pat]=records
                group=[np.mean([[z['regret'],z['hit']] for z in a],axis=0) for a in rows.values()]
                agg=np.mean(group,axis=0).tolist() if group else [None,None]
                out[endpoint+('_full' if full else '_available')]=dict(patients=rows,regret=agg[0],hit=agg[1],menus=sum(map(len,rows.values())))
        store[m]=out
    (folder/'sc-scored.json').write_text(json.dumps(store,indent=2,allow_nan=False))
    print([(m,v['S_full']['regret'],v['S_full']['hit']) for m,v in store.items()])


if __name__=='__main__':
    par=argparse.ArgumentParser(); pars=par.add_subparsers(dest='task',required=True)
    a=pars.add_parser('prepare'); a.add_argument('--folder',type=Path,required=True)
    a=pars.add_parser('lock'); a.add_argument('--features',type=Path,required=True);a.add_argument('--folder',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a=pars.add_parser('score');a.add_argument('--out',type=Path,required=True);a.add_argument('--official',type=Path,required=True)
    args=par.parse_args()
    if args.task=='prepare':split(args.folder)
    elif args.task=='lock':lock(args.features,args.folder,args.out)
    else:score(args.out,args.official)

