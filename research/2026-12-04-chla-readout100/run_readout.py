"""Leave two biological origins out, learn a direction only on remaining origins."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import os,copy,pickle,json,sys
from functional import splits,inputs,select,mix,SPECS,measured_direct
from direction import pack,Fold,dump,report,loss,sha
from test_measured import row_records
from panels import dalin
from pdo import read
OLD=(Path.cwd().parent/'lcw_stage2_direction100_20261204').resolve()
OUT=Path('out');OUT.mkdir(exist_ok=True)
def panels(tag):
    if tag=='CHLA9':
        e=pickle.load(open(OLD/'raw/chla.pkl','rb'));rows,reps=row_records(e,'low')
        return pack(rows,e.acts['low'],tag),reps,None
    if tag.startswith('PDO'):
        d,r,refs,j=read()
        if tag=='PDOreverse':
            d.start=np.stack([v[-1] for v in refs]);d.mid=np.stack([v[:-1].mean(0) for v in refs])
        if tag=='PDOsingle':d.mid=np.stack([v[-1] for v in refs])
        return d,r,j
    orig=Path.cwd()
    try:
        os.chdir(OLD);rows,actions,_=dalin()
    finally:os.chdir(orig)
    return pack(rows,actions,'Dalin'),None,None

def verified_pairs(tag,d,rep,i,j):
    if tag=='CHLA9':
        aa=rep[[i,j]];wins=aa.argmax(1)
        if not (np.all(np.isclose(aa,aa.max(1,keepdims=True),atol=1e-10,rtol=0).sum(1)==1) and (wins==wins[:,[0]]).all()):return None
        a,b=wins[:,0]
    elif tag.startswith('PDO'):
        winners=[]
        for row in (i,j):
            possible=[a for a,v in enumerate(rep[row]) if all(min(v)>max(w) for k,w in enumerate(rep[row]) if k!=a)]
            if len(possible)!=1:return None
            winners.append(possible[0])
        a,b=winners
    else:return None
    return (int(a),int(b)) if a!=b else None

def main(tag):
    d,rep,meta=panels(tag);pool=np.arange(len(d.ids));outer=splits(d,pool)
    trainpanel=tag=='CHLA9'
    if not trainpanel:locked=json.load(open('locked.json'))['path']
    raw=defaultdict(list);tests=[];traces=[];weightidx=[];allinner=[];foldchecks=[]
    for f,(tr,pairs) in enumerate(outer):
        i,j=pairs.T;w={};b,x=inputs(d,tr,pairs,w);orig=Fold(d,tr,pairs)
        neednested=trainpanel or tag=='PDO'
        if neednested:
            inner=[(pa,inputs(d,t,pa)) for t,pa in splits(d,tr)]
            path,log=select(d,inner)
            traces.append(dict(held=sorted(set(d.ids[i])),steps=log))
        if trainpanel:
            allinner.append((pairs,(b,x)))
        if not trainpanel:path=locked
        p,q=mix(b,x,path)
        if f==0:
            alt=copy.copy(d);alt.y=d.y.copy();alt.y[np.setdiff1d(pool,tr)]=np.random.default_rng(244).normal(0,1e4,(len(pool)-len(tr),len(d.acts)))
            bb,xx=inputs(alt,tr,pairs);foldchecks.append(float(np.abs(bb-b).max()+np.abs(xx-x).max()))
        assert np.allclose(b,orig.b,atol=1e-12)
        cols=dict(i=i,j=j,fold=np.full(len(i),f),y=d.y[i],common=b,own=p,swapped=q,direct=orig.direct,direct_full=orig.direct2,
                  measured_direct=measured_direct(d,tr,pairs))
        for k,v in cols.items():raw[k].append(v)
        lookup={tuple(t):k for k,t in enumerate(pairs)}
        for h,(u,v) in enumerate(pairs):
            if u>=v:continue
            ab=verified_pairs(tag,d,rep,u,v)
            if ab:
                a,bb=ab
                tests.append(dict(fold=f,i=int(u),j=int(v),stage=d.stage[u],ids=d.ids[[u,v]].tolist(),a=a,b=bb,
                    drugs=[d.acts[a],d.acts[bb]],training_origins=int(len(set(d.ids[tr[d.stage[tr]==d.stage[u]]])))))
        selected={(k,h) for (k,t,h),s in zip(SPECS,path) if s}
        with (OUT/(tag+'_'+str(f)+'_weights.pkl')).open('wb') as fp:
            pickle.dump(({k:v for k,v in w.items() if k in selected},path,tr,pairs,orig.weights),fp)
        weightidx.append(dict(train=tr.tolist(),pairs=pairs.tolist(),path=path))
    if trainpanel:
        locked,log=select(d,allinner);dump('locked.json',dict(path=locked,trace=log,catalog=SPECS,source='CHLA9 only'))
    raw={k:np.concatenate(v) for k,v in raw.items()}
    rowkeys=list(zip(d.ids[raw['i']],d.stage[raw['i']]))
    if trainpanel:
        old=np.load(OLD/'out/CHLA9_low.npz')
        assert all(np.array_equal(raw[k],old[k]) for k in ['i','j','y','common','direct','direct_full'])
        raw.update(old=old['own'],old_swap=old['swapped'])
    raw['antiswap']=(raw['own']+raw['swapped'])/2
    np.savez_compressed(OUT/(tag+'.npz'),**raw)
    dump(OUT/(tag+'_design.json'),weightidx)
    methods=[k for k in raw if k not in ('i','j','fold','y')]
    per={k:report(loss(raw['y'],raw[k]),rowkeys) for k in methods}
    for case in tests:
        a,b=case['a'],case['b'];k=np.flatnonzero((raw['fold']==case['fold'])&(raw['i']==case['i']))[0]
        l=np.flatnonzero((raw['fold']==case['fold'])&(raw['i']==case['j']))[0]
        def metrics(p):
            v=float(p[k,a]-p[k,b]);w=float(p[l,b]-p[l,a])
            return dict(margins=[v,w],did=v+w,strict=bool(min(v,w)>1e-10),full=bool(p[k].argmax()==a and p[l].argmax()==b))
        case['result']={h:metrics(raw[h]) for h in methods+['y']}
        if trainpanel:
            tr=np.array(weightidx[case['fold']]['train']);ts=tr[d.stage[tr]==case['stage']]
            delta=d.y[ts,a]-d.y[ts,b];case['training_signs']=[int((delta>0).sum()),int((delta<0).sum())]
    avg={name:float(np.mean(list(v.values()))) for name,v in per.items()}
    flip={n:{'strict':sum(c['result'][n]['strict'] for c in tests),'DID':sum(c['result'][n]['did']>1e-10 for c in tests),'full':sum(c['result'][n]['full'] for c in tests)} for n in methods}
    diff={}
    for n in ['common','direct','direct_full','swapped','measured_direct']:
        delta=np.array([v-per[n][g] for g,v in per['own'].items()])
        diff[n]=dict(mean=float(delta.mean()),jack_max=float(max((delta.sum()-delta)/(len(delta)-1))),origins_improved=int((delta< -1e-10).sum()))
    result=dict(tag=tag,rows=len(rowkeys),origins=len(per['own']),stages=sorted(set(d.stage)),folds=len(outer),menu=len(d.acts),
                pairs=len(tests),flip=flip,scores=avg,by_origin=per,delta=diff,cases=tests,held_y_poison=foldchecks,
                gate=bool(tests and flip['own']['strict']>flip['swapped']['strict'] and all(v['jack_max']< -1e-10 for v in diff.values())))
    dump(tag+'_results.json',result)
    if traces:dump(tag+'_trace.json',traces)
    print(tag,json.dumps([avg,flip['own'],flip['swapped'],len(tests),result['gate']]),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:main(k)

