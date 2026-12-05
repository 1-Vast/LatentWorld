"""Freeze two development histories before opening their external assessment."""
from itertools import combinations
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
from design import Model,arm_delta,center,develop,fit,metrics,raw_ridge,write
from panels import busch_data,comp_fold,func_fold,lineages
OUT=Path('outputs');OUT.mkdir(exist_ok=True)

def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build():
    d=dict(lineages())['G-csf','M-csf']
    tr=np.flatnonzero(d['split']=='train'); va=np.flatnonzero(d['split']=='dev')
    assert (len(tr),len(va))==(27,9)
    rounds=develop([comp_fold(d,tr,va)],'composition')
    human,train,_=busch_data()
    folds=[func_fold(human,train[train!=i],np.array([i])) for i in train]
    drug=develop(folds,'drug')
    write('lock.json',dict(composition=rounds,functional=drug,sources={n:fingerprint(n) for n in ['PROTOCOL.md','design.py','panels.py','experiment.py']}))
    print('LOCK',fingerprint('lock.json'))

def freeze_model(tag,m):
    with (OUT/(tag+'.pkl')).open('wb') as f:pickle.dump(m,f)
def splits(core):
    tr=np.flatnonzero(core['split']=='train');te=np.flatnonzero(core['split']=='test')
    return tr,te

def swap_by(p,truth,strata):
    ii=[];jj=[]
    for i,v in enumerate(strata):
        alt=np.flatnonzero(strata==v);alt=alt[alt!=i]
        for j in alt:ii.append(i);jj.append(j)
    result=[]
    for i in sorted(set(ii)):
        sel=np.array(jj)[np.array(ii)==i]
        result.append(np.mean((truth[i]-p[sel])**2))
    return dict(n=len(result),rmse=float(np.sqrt(np.mean(result))) if result else None,
                own=float(np.sqrt(np.mean((truth[sorted(set(ii))]-p[sorted(set(ii))])**2))) if result else None)

def composition(d,path,tag):
    tr,te=splits(d); f=comp_fold(d,tr,te);x=f['query'];y=f['vy']
    m=fit(f,path); freeze_model(tag,m)
    p=m.predict(x);b=np.tile(f['base'],(len(x),1))
    # Separate strong direct same-input ridge per paired arm.
    direct=[raw_ridge(f['x'],d['obs'][tr,a],x) for a in (0,1)]
    from design import simplex
    predictions=dict(zero=np.zeros_like(y),marginal=np.tile(d['marginal'],(len(x),1)),common=b,
                     direct=simplex(direct[0])-simplex(direct[1]),interaction=p)
    losses={k:np.mean((v-y)**2,axis=1) for k,v in predictions.items()}
    diff=losses['common']-losses['interaction'];n=len(y)
    rng=np.random.default_rng(4401)
    boot=np.mean(rng.choice(diff,(10000,n)),1)
    raw=d['count'][te];depth=raw.sum(-1);valid=depth.min(1)>1
    noise=(1-(d['obs'][te][valid]**2).sum(-1))/np.maximum(depth[valid]-1,1)
    noise=float(noise.sum(1).mean()/y.shape[1]) if valid.any() else None
    r=p-b;e=y-b
    r2=float(np.mean(r*r)); alignment=float(np.mean(r*e))
    np.savez_compressed(OUT/(tag+'.npz'),truth=y,ids=d['group'][te],n=depth,source_n=d['source_n'][te],**predictions)
    return dict(arms=tag,train=len(tr),test=n,ids=d['group'][te].tolist(),n=depth.tolist(),source_n=d['source_n'][te].tolist(),
                rmse={k:float(np.sqrt(v.mean())) for k,v in losses.items()},macro_rmse={k:float(np.sqrt(v).mean()) for k,v in losses.items()},
                swap=swap_by(p,y,np.minimum(d['source_n'][te],2)),gain=float(diff.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                leave_one_range=[float(min((diff.sum()-diff)/(n-1))),float(max((diff.sum()-diff)/(n-1)))],
                nonzero=int(np.sum(losses['zero']>0)),sse_shares=(losses['zero']/max(losses['zero'].sum(),1e-12)).tolist(),
                supported=int(sum(valid)),noise_mse_supported=noise,
                restricted={k:float(v[valid].mean()) for k,v in losses.items()} if valid.any() else {},
                inner_product=alignment,correction_energy=r2,oracle_scale_diagnostic=alignment/r2 if r2>1e-16 else None)
def busch(path):
    d,tr,te=busch_data(); f=func_fold(d,tr,te);m=fit(f,path);freeze_model('Busch',m)
    obs=m.predict(f['query']);pred=m.predict(f['forecast'])
    def direct(j):
        idx=tr[d.protocol[tr]==d.protocol[j]]
        return raw_ridge(d.s[idx],d.y[idx],d.s[[j]])[0]
    table=dict(zero=np.zeros_like(pred),common=np.tile(f['base'],(len(te),1)),direct=np.array([direct(j) for j in te]),
               measured=obs,forecast=pred)
    y=d.y[te]
    result={key:metrics(y,v) for key,v in table.items()}
    for key in ('forecast','measured'):
        rows=[]
        for i,j in enumerate(te):
            partners=np.flatnonzero((d.protocol[te]==d.protocol[j])&(te!=j))
            rr=[metrics(y[[i]],table[key][[h]]) for h in partners]
            rows.append({k:np.mean([r[k] for r in rr]) for k in rr[0]})
        result[key+'_swap']={k:float(np.mean([a[k] for a in rows])) for k in rows[0]}
    np.savez_compressed(OUT/'Busch.npz',truth=y,protocol=d.protocol[te],ids=np.array(d.ids)[te],rep=d.repy[te],**table)
    repeats=[metrics(d.repy[te,:,1-i],d.repy[te,:,i]) for i in (0,1)]
    floor=0
    for group in set(d.protocol[te]):
        yy=y[d.protocol[te]==group];floor+=len(yy)*(yy.max(1).mean()-yy.mean(0).max())/len(y)
    return dict(results=result,hindsight_floor=float(floor),cross_rep_regret=float(np.mean([s['regret'] for s in repeats])),n=len(te))
def confirm(lockhash):
    assert fingerprint('lock.json')==lockhash
    path=json.loads(Path('lock.json').read_text())
    assert all(fingerprint(n)==h for n,h in path['sources'].items())
    res={}
    for arms,d in lineages():
        name='__'.join(arms).replace(' ','_')
        res[name]=composition(d,path['composition'],name)
    write('confirmation.json',dict(composition=res,Busch=busch(path['functional']),lock=lockhash))
if __name__=='__main__':
    if sys.argv[1]=='develop':build()
    elif sys.argv[1]=='confirm':confirm(sys.argv[2])

