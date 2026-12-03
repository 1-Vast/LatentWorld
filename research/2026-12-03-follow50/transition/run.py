from study import *
from direct_match import Direct, GRID
import os,argparse,time
def splitdefs():
    tr=np.flatnonzero(role=='train');va=np.flatnonzero(role=='val');te=np.flatnonzero(role=='test')
    out={'fixed':(tr,va,te,False),'repeat':(tr[rep[tr]=='rep1'],va[rep[va]=='rep1'],te[rep[te]=='rep2'],False)}
    pool=np.flatnonzero(role!='extra')
    for k,units in enumerate(strat('follow50/outer/',drug[pool],5)):
        ids=pool[np.isin(drug[pool],units)];avail=pool[~np.isin(drug[pool],units)]
        valset=strat(f'follow50/develop/{k}',drug[avail],5)[k]
        out[f'fold{k}']=(avail[~np.isin(drug[avail],valset)],avail[np.isin(drug[avail],valset)],ids,True)
    return out
def selected(tr,va,work):
    model=Fold(tr);initial=START.copy();base=model.take(va,initial,None);pi=region(va)
    ref=summary(va,pi,base['single'],base['open']);current,conf,cur=1.,initial,base
    vpath=dict(base_single=base['single'],base_open=base['open'],ids=va,pi=pi)
    history=[]
    for n,(name,opts) in enumerate(CANDIDATES,21):
        c={**conf,'on':1,**opts};co=model.fit(c);p=model.take(va,c,co)
        movement=lambda pp:float(max(np.max(abs(pp['single']-cur['single'])),np.max(abs(pp['open']-cur['open']))))
        move=movement(p);fallback=False
        if move<1e-10:
            c['lam']=c['lam']*1.4;co=model.fit(c);p=model.take(va,c,co);fallback=True;move=movement(p)
        assert move>1e-10,(n,move)
        err=summary(va,pi,p['single'],p['open']);score=objective(err,ref);accept=score<current-1e-9
        history.append(dict(round=n,name=name,before=current,score=score,accepted=bool(accept),movement=move,
                            fallback=fallback,components=err,config=c))
        vpath[f'{n}_single']=p['single'];vpath[f'{n}_open']=p['open']
        if accept:conf,current,cur=c,score,p
    direct=Direct(tr);A,P=direct.kernels(va);scores=[]
    for c in GRID:
        co=direct.fit(c);sp=direct.apply(A,c,co);ep=direct.apply(P,c,co)
        scores.append(objective(summary(va,pi,sp,ep),ref))
    bestd=GRID[int(np.argmin(scores))]
    lock=dict(train=tr.tolist(),val=va.tolist(),ref=ref,config=conf,rounds=history,final=current,
              direct=list(bestd),direct_scores=scores)
    savej(work/'lock.json',lock);np.savez_compressed(work/'development.npz',**vpath)
    return model,conf,bestd
def scoretest(tr,ii,model,conf,dconf,work,suffix):
    pi=region(ii)
    coef=model.fit(conf)
    selected=model.take(ii,conf,coef,True);old=model.take(ii,START,None,True)
    if not (work/'weights.npz').exists():model.persist(work/'weights.npz',conf,coef)
    direct=Direct(tr);dc=direct.fit(dconf);A,P=direct.kernels(ii)
    od,ed=direct.apply(A,dconf,dc),direct.apply(P,dconf,dc)
    if not (work/'direct-weights.npz').exists():np.savez_compressed(work/'direct-weights.npz',coef=dc,settings=dconf,tr=tr)
    out={**selected,'v0single':old['single'],'v0open':old['open'],'directsingle':od,'directopen':ed}
    out.update(ii=ii,pi=pi,training=tr)
    np.savez_compressed(work/(suffix+'.npz'),**out)
    score={k:summary(ii,pi,s,e) for k,s,e in [('selected',selected['single'],selected['open']),('old',old['single'],old['open']),('direct',od,ed)]}
    if len(pi):
        for k in ['carry','common','restart','swapped','swap_rep','straight']:
            score[k]=groupscore(out[k],y[b[pi]],drug[b[pi]])
        mean=lambda p:float(np.sqrt(groupscore(p,y[b[pi]],drug[b[pi]])))
        print(work.name,suffix,'scores',round(mean(out['open']),5),round(mean(ed),5),round(mean(out['swapped']),5),flush=True)
    savej(work/(suffix+'.json'),score)
def main(name):
    tr,va,te,refit=splitdefs()[name];work=PROJ/name;work.mkdir(exist_ok=True)
    assert not set(drug[tr])&set(drug[te]) and not set(drug[va])&set(drug[te]) and not set(drug[tr])&set(drug[va])
    if name=='repeat':assert set(rep[tr])==set(rep[va])=={'rep1'} and set(rep[te])=={'rep2'}
    print('begin',name,len(tr),len(va),len(te),flush=True)
    model,conf,dconf=selected(tr,va,work)
    print('locked',name,flush=True)
    if refit:
        tr=np.sort(np.r_[tr,va]);model=Fold(tr)
    scoretest(tr,te,model,conf,dconf,work,'test')
    if name=='fixed':scoretest(tr,np.flatnonzero(role=='extra'),model,conf,dconf,work,'extra')
    (work/'DONE').write_text('complete')
if __name__=='__main__':
    for name in sys.argv[1:]:main(name)
