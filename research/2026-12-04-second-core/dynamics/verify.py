"""Rescore archived arrays, check official partitions, poison unseen external targets."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import external
import experiment


def formal(study):
    bag = np.load(study+'-bags.npz')
    z = np.load(study+'-blind.npz')
    assert hashlib.sha256(Path(study+'-blind.npz').read_bytes()).hexdigest() == Path(study+'-blind.sha256').read_text()
    groups = bag['meta'][:,2]
    s = json.loads(Path(study+'-summary.json').read_text())
    p = json.loads(Path(study+'-pools.json').read_text())
    arrays = np.load(study+'-pools.npz')
    compared = {}
    for kind, score in [('primary',s['rmse_equal_culture']),('pool',p['rmse'])]:
        for name,expected in score.items():
            cl = {}
            for h in s['test_windows']:
                left,mid,end = z[h+'/rows'].T
                ix = mid if kind=='primary' and name.startswith('first') else end
                truth = bag['mean'][ix,:,0]
                g = groups[left]
                pred = z[h+'/'+name] if kind=='primary' else arrays[h+'/'+name]
                if name=='swap':
                    index = z[h+'/swap_index']
                elif kind=='pool' and name.startswith(('observable','sentinel')):
                    donors=bag['meta'][left,3]
                    index=np.where((g[:,None]==g[None,:]) & (donors[:,None]!=donors[None,:]))[0]
                else:
                    index=np.arange(len(end))
                for k in np.unique(g):
                    per=[]
                    for j in np.flatnonzero(g==k):
                        rows=np.flatnonzero(index==j)
                        if len(rows):
                            per.append(np.mean((pred[rows]-truth[j])**2))
                    if per:
                        cl.setdefault(str(k),[]).append(np.mean(per))
            value=np.sqrt(np.mean([np.mean(v) for v in cl.values()]))
            compared[kind+'/'+name]=abs(float(value-expected))
    return {'scores':len(compared),'max_abs_difference':max(compared.values())}


def other(name):
    f=np.load(name+'-source.npz')
    a=np.load(name+'-forecast.npz')
    assert hashlib.sha256(Path(name+'-forecast.npz').read_bytes()).hexdigest()==Path(name+'-forecast.sha256').read_text()
    score=json.loads(Path(name+'-external.json').read_text())
    x=f['x']
    compared = []
    for method,v in score['rmse'].items():
        bydonor=[]
        for j in range(len(x)):
            errors=[]
            for u,label in enumerate(f['types']):
                for start in range(x.shape[2]-2):
                    pred=a[f'{label}-{start}/{method}'][j]
                    errors.append(np.mean((pred-x[j,u,start+2])**2))
            bydonor.append(np.mean(errors))
        compared.append(abs(np.sqrt(np.mean(bydonor))-v))
    diff, arrays=0.,0
    for j in range(len(x)):
        for u,label in enumerate(f['types']):
            for start in range(x.shape[2]-2):
                block=x[:,u,start:start+3].copy()
                block[j,1:]=173.
                changed,sw,_=external.fit_window(block,j)
                changed['wrong_deviation']=sw
                for k,pred in changed.items():
                    if k=='measured':
                        continue
                    diff=max(diff,float(np.max(abs(pred-a[f'{label}-{start}/{k}'][j]))))
                    arrays+=1
    return dict(scores=len(compared),max_abs_difference=max(compared),held_future_poison_max_change=diff,
                poisoned_open_loop_arrays=arrays)


def main():
    a=np.load(experiment.BASE/'large/temporal/edges.npz')
    sets={}
    for role in np.unique(a['split']):
        use=a['split']==role
        sets[str(role)]={k:set(a[k][use].tolist()) for k in ('trajectory_id','group_id','source_canonical_donor_id')}
    overlap={k:{r+'/'+s:len(sets[r][k]&sets[s][k]) for r in sets for s in sets if r<s} for k in next(iter(sets.values()))}
    count={r:{k:len(v) for k,v in sets[r].items()} for r in sets}
    answer={'formal_partitions':count,'partition_overlap':overlap,
            'formal':{n:formal(n) for n in ('Cuomo','Jerber')},
            'external':{n:other(n) for n in ('heart','activation')}}
    if len(sys.argv)>1:
        replay=Path(sys.argv[1]); n=0;maximum=0.
        for f in ('Cuomo-blind.npz','Jerber-blind.npz','Cuomo-pools.npz','Jerber-pools.npz','heart-forecast.npz','activation-forecast.npz'):
            old,new=np.load(f),np.load(replay/f)
            assert set(old.files)==set(new.files)
            for key in old.files:
                maximum=max(float(np.max(abs(old[key]-new[key]))),maximum)
                n+=1
        answer['fresh_retrain']={'arrays':n,'max_abs_difference':maximum}
    Path('verification.json').write_text(json.dumps(answer,indent=2))
    print(json.dumps(answer))


if __name__=='__main__':
    main()
