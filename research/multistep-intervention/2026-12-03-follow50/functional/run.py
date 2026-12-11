import itertools,json,hashlib,sys
from pathlib import Path
import numpy as np
from study import ROOT,dump
from model import B,EDITS,DIRECT,Data,predict,evaluate,objective
D=Data()
ALL=tuple(range(6))
OUTER=[(f'pair_{a}{b}',tuple(i for i in ALL if i not in (a,b)),(a,b)) for a,b in itertools.combinations(ALL,2)]
OUTER.append(('new_line',ALL,(6,)))
METRICS=['hit','regret','pair_accuracy','branch_rmse']
def dev(tr,c,mode):
    rows=[];pred=[]
    for held in tr:
        fit=[g for g in tr if g!=held]
        p,_=predict(D,fit,c,mode)
        pred.append(p[held]);rows.append(evaluate(D,p,held))
    avg=np.mean(rows,0)
    return float(objective(avg)),np.stack(pred),avg

def select(tr,mode,store):
    cfg=B.copy();score,p,initial=dev(tr,cfg,mode)
    trace=[];archive={'initial':p};count=0
    for i,(title,key,v) in enumerate(EDITS):
        if mode=='direct' and i in DIRECT:title,key,v=DIRECT[i]
        contender={**cfg,key:v};s,q,vals=dev(tr,contender,mode)
        step=float(np.max(abs(q-p)));fallback=False
        if step<1e-11:
            # Additional functional amplitude comparison at this iteration if its primary feature is constant.
            contender={**contender,'amp':cfg['amp']*(.85+(i+1)*.023)};s,q,vals=dev(tr,contender,mode)
            step=float(np.max(abs(q-p)));fallback=True
        if step<=1e-11:raise AssertionError((mode,i,step))
        count+=1;accept=s<score-1e-9
        trace.append(dict(round=i+1,operator=title,field=key,value=v,previous=score,candidate=s,
                          dev_scores=vals.tolist(),prediction_change=step,accepted=bool(accept),fallback=fallback))
        archive[f'candidate_{i+1}']=q
        if accept:cfg,score,p=contender,s,q
    np.savez_compressed(store,**archive)
    return dict(initial=initial.tolist(),config=cfg,selection=score,trace=trace,count=count)

def actiononly(d,tr,rec):
    tr=np.asarray(tr);s=d.seq[tr]
    method,weight=rec
    if method=='median':ref=np.median(s,axis=0)
    elif method=='up':ref=d.aux[0,tr].mean(0)
    elif method=='mono':ref=d.aux[1,tr].mean(0)
    elif method=='rank':ref=s.mean(0).mean()+s.std()*(np.argsort(np.argsort(s,axis=1),axis=1)/(s.shape[1]-1)-.5).mean(0)
    else:
        from model import projected
        ref=np.mean([projected(d,g,d.seq[g],{**B,'top':.5,'ordinal':.35}) for g in tr],0)
    base=(1-weight)*s.mean(0)+weight*ref
    return np.tile(base,(len(d.x),1))
def select_common(tr):
    opts=[]
    for name,w in itertools.product(('median','up','mono','rank','pair'),(.0,.15,.45,.8)):
        rows=[evaluate(D,actiononly(D,[u for u in tr if u!=g],(name,w)),g) for g in tr]
        opts.append((float(objective(np.mean(rows,0))),name,w))
    s,k,w=min(opts);return dict(choice=[k,w],selection=s)

def develop():
    folder=ROOT/'development';folder.mkdir(exist_ok=True)
    info={}
    for name,tr,he in OUTER:
        record={k:select(tr,k,folder/f'{name}-{k}.npz') for k in ('open','direct')}
        record['action_only']=select_common(tr);record['train']=tr;record['held']=he;info[name]=record
        print(name,[round(record[k]['selection'],5) for k in ('open','direct','action_only')],flush=True)
    dump('lock.json',info)
def test(only=None):
    ks=json.loads((ROOT/'lock.json').read_text());out=ROOT/'test';out.mkdir(exist_ok=True)
    records=[]
    for name,tr,he in OUTER:
        if only is not None and name!=only:continue
        assert not set(tr)&set(he)
        lock=ks[name];c=lock['open']['config']
        pp,w=predict(D,tr,c);pd,wd=predict(D,tr,lock['direct']['config'],'direct')
        ps,_=predict(D,tr,c,override='skip');pr,_=predict(D,tr,c,override='restart')
        pc=actiononly(D,tr,('median',0));pa=actiononly(D,tr,lock['action_only']['choice'])
        swap=np.arange(len(D.x))
        if len(he)==2:
            swap[list(he)]=list(reversed(he))
            pw,_=predict(D,tr,c,override='swap',swap=swap)
            pwhole,_=predict(D,tr,c,override='whole_swap',swap=swap)
        else:
            candidates=[];full=[]
            for g in tr:
                swap[he[0]]=g;tmp,_=predict(D,tr,c,override='swap',swap=swap);candidates.append(tmp)
                tmp,_=predict(D,tr,c,override='whole_swap',swap=swap);full.append(tmp)
            pw=np.mean(candidates,axis=0);pwhole=np.mean(full,axis=0)
        cols={'open':pp,'direct':pd,'old_common':pc,'tuned_common':pa,'skip':ps,'swap_update':pw,
              'swap_whole':pwhole,'measured_mid':pr,'own_additive':np.tile(w['base'],(len(D.x),1)),'identity':pp*0,
              'developerouted':pp if lock['open']['selection']<lock['action_only']['selection'] else pa}
        saved={key:mat[list(he)] for key,mat in cols.items()}
        np.savez_compressed(out/(name+'.npz'),ids=he,train=tr,**saved)
        np.savez_compressed(out/(name+'-weights.npz'),**{'open_'+k:v for k,v in w.items()},**{'direct_'+k:v for k,v in wd.items()})
        for j in he:
            for bi,b in enumerate(D.blocks[j]):
                a=np.asarray(b['a']);y=np.array(b['y'])
                rec=dict(fold=name,g=int(j),block=bi,action=a.tolist(),y=y.tolist(),scores={},pred={})
                for key,p in cols.items():
                    if key=='measured_mid' and not np.isfinite(D.m[j,0]):continue
                    v=p[j,a];from model import measure
                    rec['pred'][key]=v.tolist();rec['scores'][key]=measure(y,v).tolist()
                records.append(rec)
    if only is None:dump('test/groups.json',records)
if __name__=='__main__':(develop if sys.argv[1]=='dev' else test)()
