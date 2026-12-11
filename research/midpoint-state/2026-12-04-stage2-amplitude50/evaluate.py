"""Open independent menus only after verifying development lock; score by biological origin."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json,pickle,sys
import numpy as np
from data import ewing,historical
from develop import METHODS,LANES,OUT,basehash,dump,savefit,sha
from head import make
from policy import apply,buildrows,firstbest,regret

def score(y,p,b):
    choice=firstbest(p);prior=firstbest(b)
    rb=regret(y,b);rp=regret(y,p)
    return np.array([rp,float(not np.array_equal(choice,prior)),float(rb-rp>1e-9),float(rp-rb>1e-9),
                     float(np.mean((p-y-(p-y).mean())**2)),float(np.mean(np.isclose(y[choice],y.max(),atol=1e-9,rtol=0)))])
LABEL=['regret','switch','beneficial','harmful','centered_mse','top_hit']
def report(buffer):
    res={}
    for key,by in buffer.items():
        persons={p:np.mean(vals,axis=0) for p,vals in by.items()}
        v=np.mean(list(persons.values()),axis=0)
        res[key]={**dict(zip(LABEL,v.tolist())), 'by_origin':{k:float(t[0]) for k,t in persons.items()}}
    return res
def ray_oracle(y,b,r):
    i,j=np.triu_indices(len(b),1);den=r[i]-r[j];keep=abs(den)>1e-10
    vals=(b[j[keep]]-b[i[keep]])/den[keep];vals=np.unique(np.r_[0.,1.,vals[(vals>0)&(vals<1)]])
    grid=np.unique(np.r_[vals,(vals[1:]+vals[:-1])*.5])
    return min(regret(y,b+t*r) for t in grid)
def local_scale(d,train,lane):
    rows=[]
    for g in np.unique(d.ids[train]):
        tr=train[d.ids[train]!=g];te=train[d.ids[train]==g]
        if not len(tr):continue
        rr,_=make(d,tr,te);rows+=rr
    if not rows:return 0.
    c=v=0.
    for b,r,y,s,_,w in buildrows({'local':rows},lane,'mse'):
        c+=w*np.mean((r-r.mean())*((y-b)-(y-b).mean()))/s**2;v+=w*np.var(r)/s**2
    return float(np.clip(c/max(1e-14,v),0,1))
def assess(d,folds,paths,label):
    buf=defaultdict(lambda:defaultdict(list));diag=defaultdict(list);sens=defaultdict(lambda:defaultdict(list))
    arrays={};refs=[];summ=[]
    for fi,(tr,te) in enumerate(folds):
        rows,w=make(d,tr,te);savefit(label+str(fi),w);refs.append(basehash(rows))
        local={lane:local_scale(d,tr,lane) for lane in LANES} if label in ('Ewing_pair','Ewing_one') else {}
        for ri,row in enumerate(rows):
            b,y=row['b'],row['y'];ident=row['id'];k=f'{fi}/{ri}'
            arrays[k+'/b']=b;arrays[k+'/y']=y
            summ.append(dict(key=k,origin=ident,stage=row['stage'],training=sorted(set(d.ids[tr].tolist()))))
            for lane in LANES:
                for mode in METHODS:
                    pol=paths[lane][mode];scores,a,c=apply(row,lane,mode,pol)
                    prefs=lane+'/'+mode+'/';r=row[lane][0][mode]
                    diag[prefs+'alpha'].append(a);diag[prefs+'crossing'].append(c)
                    diag[prefs+'oracle'].append(ray_oracle(y,b,r))
                    if mode=='mse':
                        avg,_,_=apply(row,lane,mode,pol,row['average']);scores['average_shift']=avg['gate']
                        if lane in local:scores['local']=b+local[lane]*r
                    for name,p in scores.items():
                        buf[prefs+name][ident].append(score(y,p,b))
                        arrays[k+'/'+prefs+name]=p
                        if mode=='mse' and name in ('common','direct','gate','full') and hasattr(d,'all_doses'):
                            tt=d.all_doses[row['row']]
                            # Fixed primary decision also evaluated separately on each technical replicate.
                            extra={'dose3':np.nanmean(tt[2],axis=1),'dose5':np.nanmean(tt[4],axis=1),
                                   'all7':np.nanmean(tt,axis=(0,2))}
                            extra.update({'technical'+str(j+1):tt[3,:,j] for j in range(3)})
                            for e,t in extra.items():
                                if np.isfinite(t).all():
                                    sens[prefs+name+'/'+e][ident].append(score(t,p,b));arrays[k+'/label_'+e]=t
                    for variant in ['swap','whole']:
                        values=row[lane+'_'+variant]
                        if values:
                            pp=[apply(row,lane,mode,pol,u)[0]['gate'] for u in values]
                            buf[prefs+variant][ident].append(np.mean([score(y,v,b) for v in pp],axis=0))
                            arrays[k+'/'+prefs+variant]=np.stack(pp)
        assert refs[-1]==basehash(rows)
    np.savez_compressed(OUT/(label+'.npz'),**arrays)
    (OUT/(label+'_index.json')).write_text(json.dumps(summ))
    return dict(metrics=report(buf),diagnosis={k:float(np.mean(v)) for k,v in diag.items()},sensitivity=report(sens),
                n_origins=len({r['origin'] for r in summ}),n_unique_menus=len({(r['origin'],r['stage'],r['key'].split('/')[-1]) for r in summ}) if label=='Busch' else len({(r['origin'],r['stage']) for r in summ}),
                n_folds=len(folds),steps=sorted({r['stage'] for r in summ}),baseline_hash=refs)
def leave(d,k):
    unique=np.unique(d.ids)
    return [(np.flatnonzero(~np.isin(d.ids,h)),np.flatnonzero(np.isin(d.ids,h))) for h in combinations(unique,k)]
def run(digest):
    assert sha('lock.json')==digest
    lock=json.loads(Path('lock.json').read_text());assert all(sha(p)==h for p,h in lock['scripts'].items())
    assert sha('base_lock.json')==lock['base_sha']
    bus,tr,te,_=historical();z,short=ewing()
    info=dict(lock=digest,acts=z.acts,panels={})
    for name,data,folds in [('Ewing_pair',z,leave(z,2)),('Ewing_one',z,leave(z,1)),('Ewing_restart',short,leave(short,2)),('Busch',bus,[(tr,te)])]:
        info['panels'][name]=assess(data,folds,lock['paths'],name)
    dump('results.json',info)
if __name__=='__main__':run(sys.argv[1])

