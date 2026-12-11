"""Evaluate the frozen direction and the replicate/lineage gate without tuning on the new study."""
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
import pickle,sys
import numpy as np
from direction import *
from train import baseline_sha
from panels import chla,os_panel,dalin

def row_records(e,mode,wt=False):
    keep=np.arange(len(e.ids)) if wt else np.flatnonzero(e.paired)
    chosen=e.reps[mode][keep]
    rows=[(e.ids[i],e.stage[i],e.wt if wt else e.start[i],e.mid[i],y.mean(1)) for i,y in zip(keep,chosen)]
    return rows,chosen

def repeatability(d,rep):
    scores=rep.transpose(0,2,1);mask=tie(scores)
    winners=mask.argmax(-1);stable=(mask.max(-1)>.999999).all(1)&(winners==winners[:,[0]]).all(1)
    pairs=[];eligible=0
    for i,j in combinations(range(len(d.ids)),2):
        if d.ids[i]==d.ids[j] or d.stage[i]!=d.stage[j]:continue
        eligible+=1
        if stable[i] and stable[j] and winners[i,0]!=winners[j,0]:
            pairs.append([str(d.stage[i]),str(d.ids[i]),d.acts[winners[i,0]],str(d.ids[j]),d.acts[winners[j,0]]])
    cross=np.mean([loss(scores[:,r],np.mean(np.delete(scores,r,axis=1),axis=1)) for r in range(3)],axis=0)
    return dict(menus=len(d.ids),independent_origins=len(set(d.ids)),stable=int(stable.sum()),same_stage_pairs=eligible,
                distinct_stable_pairs=pairs,cross_replicate_regret=average(cross,list(zip(d.ids,d.stage))),
                stable_by_stage={str(c):{str(d.ids[i]):d.acts[winners[i,0]] for i in np.flatnonzero((d.stage==c)&stable)} for c in np.unique(d.stage)})

def compare(d,path,tag,rep=None):
    folds=design(d);assert folds
    bh=baseline_sha(folds);groups=[];raw=defaultdict(list);meta=[];weights=[];bycase=[]
    oldidx=catalog().index((0,0,1.))
    for fi,f in enumerate(folds):
        p,q=blend(f,path);old,_=f.candidate(oldidx)
        cols=dict(common=f.b,direct=f.direct,direct_full=f.direct2,own=p,swapped=q,linear_mid=f.b+old)
        for n,v in dict(cols,y=f.y).items():raw[n].append(v)
        raw['i'].append(f.i);raw['j'].append(f.j)
        meta.extend([dict(fold=fi,line=str(d.ids[i]),swapped=str(d.ids[j]),stage=str(d.stage[i])) for i,j in zip(f.i,f.j)])
        groups+=f.rows;weights.append(f.weights)
    raw={k:np.concatenate(v) for k,v in raw.items()};y=raw['y']
    assert baseline_sha(folds)==bh
    sc={n:loss(y,raw[n]) for n in cols};vals={n:report(v,groups) for n,v in sc.items()}
    m={n:float(np.mean(list(v.values()))) for n,v in vals.items()}
    diff={};norig=len(vals['own']);draw=np.random.default_rng(414).integers(norig,size=(10000,norig))
    for name in ['common','direct','direct_full','swapped','linear_mid']:
        delta=np.array([v-vals[name][g] for g,v in vals['own'].items()])
        jack=[float(np.delete(delta,i).mean()) for i in range(len(delta))]
        diff[name]=dict(own_minus_comparator=float(delta.mean()),improved_origins=int((delta< -1e-10).sum()),
                        max_leave_one_origin_change=max(jack),cluster_bootstrap95=np.quantile(delta[draw].mean(1),[.025,.975]).tolist())
    keep=sorted(set(raw['i'].tolist()))
    reliable=None;repmetrics=None
    if rep is not None:
        sub=SimpleNamespace(ids=d.ids[keep],stage=d.stage[keep],acts=d.acts)
        reliable=repeatability(sub,rep[keep])
        raw['rep']=rep[raw['i']]
        repmetrics={n:[average(loss(raw['rep'][:,:,j],raw[n]),groups) for j in range(3)] for n in cols}
    agreeing={}
    for n in cols:
        agreeing[n]=float(np.mean(np.all(tie(raw['own'])==tie(raw[n]),axis=1)))
    strict=all(diff[n]['own_minus_comparator']< -1e-10 and diff[n]['max_leave_one_origin_change']< -1e-10 for n in ['common','direct','direct_full','swapped'])
    out=Path('out');np.savez_compressed(out/(tag+'.npz'),**raw)
    with (out/(tag+'_weights.pkl')).open('wb') as f:pickle.dump(weights,f)
    dump(out/(tag+'_index.json'),meta)
    lower={}
    for t in sorted(set(d.stage[keep])):
        ii=[i for i in keep if d.stage[i]==t]
        # Only a conditional mathematical lower bound for an identical-input decision, with equal menu weights in this stage.
        u=d.y[ii];lower[str(t)]=float(u.max(1).mean()-u.mean(0).max())
    return dict(metrics=m,origin_regrets=vals,differences=diff,n_origins=norig,n_folds=len(folds),menus=len(keep),scorings=len(groups),
                first_same=agreeing,replicability=reliable,replicate_scores=repmetrics,stage_constant_floor=lower,
                reviewer_hash=bh,strict_comparison=strict,
                passed=bool(reliable and reliable['distinct_stable_pairs'] and strict))
def run(lock):
    assert sha('direction_lock.json')==lock
    spec=json.loads(Path('direction_lock.json').read_text());path=spec['path']
    assert sha('PROTOCOL.md')==spec['protocol'] and all(sha(n)==v for n,v in spec['scripts'].items())
    cache=Path('raw/chla.pkl')
    if not cache.exists():
        with cache.open('wb') as f:pickle.dump(chla(),f)
    with cache.open('rb') as f:e=pickle.load(f)
    result={};all_reps={}
    for mode in ['high','all','low']:
        for wt in ([False,True] if mode=='high' else [False]):
            rows,r=row_records(e,mode,wt);d=pack(rows,e.acts[mode],'CHLA9')
            label='CHLA9_'+mode+('_wt' if wt else '')
            result[label]=compare(d,path,label,r)
            all_reps[label]=repeatability(d,r)
    for label,func in [('MG633',os_panel),('Dalin',dalin)]:
        rows,acts,note=func()
        if rows:
            d=pack(rows,acts,label);result[label]=compare(d,path,label);result[label]['coverage_note']=note
        else:result[label]=dict(coverage_note=note,menus=0)
    dump('measured.json',dict(lock=lock,panels=result,eligibility_before_splits=all_reps,excluded_CHLA9=e.excluded))
    for k,v in result.items():print(k,v.get('metrics'),v.get('passed'),flush=True)
if __name__=='__main__':run(sys.argv[1])

