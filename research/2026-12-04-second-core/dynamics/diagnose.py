"""Frozen predictor diagnostics for finite cells, matched update swaps and measured restarts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import experiment as e


def subsets(study, f):
    cache={}
    genes=f['source_observed'][np.where(f['background_id']==study)[0][0]]
    xx=f['source_x'];valid=f['source_valid']
    ids=f['source_id']; selected=(f['split']=='test') & (f['background_id']==study)
    for row in np.flatnonzero(selected):
        key=ids[row]
        if key in cache:
            continue
        bag=xx[row,valid[row]][:,genes].astype(float)
        for n in (16,32,64):
            bags=[]
            for k in range(4):
                seed=int(hashlib.sha256(f"{key}/{k}".encode()).hexdigest()[:12],16)
                idx=np.random.default_rng(seed).permutation(len(bag))[:n]
                sample=bag[idx]
                bags.append(np.stack([sample.mean(0),(sample>0).mean(0)],axis=-1))
            cache[key,n]=np.stack(bags)
    return cache


def run(study,f):
    x,noise,meta,times,spl=e.data(study)
    prefix=np.load(study+'-bags.npz')
    short=subsets(study,f);keys=prefix['key']
    params=json.loads(Path(study+'-lock.json').read_text())
    scores={}; measure={}; rates={}
    def record(label,err,groups):
        for g in np.unique(groups):
            scores.setdefault(label,{}).setdefault(str(g),[]).append(float(err[groups==g].mean()))
    for key,menu in params.items():
        j=int(key); tr=spl([j,j+1,j+2],'train'); te=spl([j,j+1,j+2],'test')
        a,b=spl([j,j+1],'train'),spl([j+1,j+2],'train')
        config=menu['corrected two'][1]
        origin=x[te[:,0]];end=x[te[:,2],:,0]; groups=meta[te[:,0],2]
        first=e.Step(x[a[:,0]],x[a[:,1]],noise[a[:,0]],config)
        second=e.Step(x[b[:,0]],x[b[:,1]],noise[b[:,0]],config)
        direct=e.Direct(x[tr[:,0]],x[tr[:,2]],*menu['direct kernel'][1])
        direct2=e.Step(x[tr[:,0]],x[tr[:,2]],noise[tr[:,0]],menu['direct moments'][1])
        for n in (16,32,64):
            inp=np.stack([short[keys[i],n] for i in te[:,0]])
            for label,pred in [
                ('open',lambda z:second.predict(first.predict(z,True),False)),
                ('direct kernel',direct.predict),('direct moments',lambda z:direct2.predict(z,True))]:
                mean_loss=np.mean([((pred(inp[:,s])[:,:,0]-end)**2).mean(1) for s in range(4)],axis=0)
                record(f'{label} n{n}',mean_loss,groups)
            mid=x[te[:,1]]
            inp_m=np.stack([short[keys[i],n] for i in te[:,1]])
            rst=np.mean([((second.predict(inp_m[:,s],True)[:,:,0]-end)**2).mean(1) for s in range(4)],axis=0)
            record(f'observed restart n{n}',rst,groups)
        for name,idx in [('source',0),('middle',1),('end',2)]:
            cov=noise[te[:,idx],:,0,0].mean(1)
            measure[key+'/'+name]={'cell_count_range':[int(prefix['n'][te[:,idx]].min()),int(prefix['n'][te[:,idx]].max())],
                                  'sampling_rmse':float(np.sqrt(cov.mean()))}
        mid=first.predict(origin,True)
        skipped=first.end+origin-first.start
        m=x[te[:,1],:,0]
        for g in set(groups):
            own=groups==g
            actual=e.center(m[own]-skipped[own,:,0])
            prediction=e.center(mid[own,:,0]-skipped[own,:,0])
            value=(actual**2).sum()
            rates[key+'/'+g]={'within_culture_mid_innovation_R2':float(1-np.square(actual-prediction).sum()/value) if value else None}
    nested={k:{g:float(np.sqrt(np.mean(v))) for g,v in d.items()} for k,d in scores.items()}
    agg={k:float(np.sqrt(np.mean([np.mean(v) for v in d.values()]))) for k,d in scores.items()}
    return {'culture_rmse':nested,'equal_culture_rmse':agg,'noise':measure,'innovation':rates}


if __name__=='__main__':
    f=np.load(e.BASE/'large/temporal/edges.npz')
    out={s:run(s,f) for s in ('Cuomo','Jerber')}
    Path('diagnostics.json').write_text(json.dumps(out,indent=2))
    print({s:v['equal_culture_rmse'] for s,v in out.items()})
