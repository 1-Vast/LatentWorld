"""At day 14, choose among continuation and the two single agents."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist

SRC=Path(os.environ.get('EMOND_ROOT','/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/drug/ecology'))
sys.path.insert(0,str(SRC))
from audit import load_raw
from composition import CALIBRATION,schedules

RIDGE=[.1,1.,10.]
WIDTH=[.5,1.,2.]


def extract():
    rows=[]
    paths=schedules()
    for line,(slopes,offsets) in CALIBRATION.items():
        f=SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx')
        raw=load_raw(f)[:,1:4]
        n=10.**np.array(offsets)[None,None,None,:,None]*raw[:,:,:,1:,:]**np.array(slopes)[None,None,None,:,None]
        ok=(raw>0).all(axis=3)
        for dose in range(3):
            arms=np.array([5+dose,14+dose,17+dose])
            assert np.all(paths[arms,:2]==5+dose)
            assert np.array_equal(paths[arms,2:],np.array([[5+dose]*2,[1]*2,[2+dose]*2]))
            for m in range(3):
                for sentinel in range(3):
                    if not ok[arms[0],m,sentinel,[0,4]].all():continue
                    score=np.arange(3)!=sentinel
                    good=ok[arms,m][:,score][:,:,[4,8]].all()
                    g=y=area=None
                    if good:
                        mid=n[arms,m][...,4][:,score,:].mean(axis=1)
                        end=n[arms,m][...,8][:,score,:].mean(axis=1)
                        assert mid.shape==end.shape==(3,2)
                        g=np.log(end/mid)
                        y=np.log(end.sum(1)/mid.sum(1))
                        a=raw[arms,m][:,:,0,:][:,score,:]
                        area=np.log(a[:,:,8].mean(1)/a[:,:,4].mean(1))
                    rows.append(dict(line=line,dose=dose,m=m,sentinel=sentinel,
                            key=(line,dose),group=(line,dose,m),a0=n[arms[0],m,sentinel,:,0],
                            a1=n[arms[0],m,sentinel,:,4],growth=g,y=y,area=area))
    return rows


def z(n):
    return np.array([np.log(n.sum()),n[1]/n.sum()])


def features(row,mid,stage):
    a=z(row['a0']); b=z(mid)
    meta=[row['dose']/2,int(row['line'].startswith('MCF7')),int('Pacli' in row['line'])]
    if stage=='start':return np.r_[a,meta,a[1]*meta[0]]
    return np.r_[a,b,b-a,meta,b[1]*meta[0],a[1]*meta[0]]


def fit_fn(x,y,kind,alpha):
    center=x.mean(0);scale=np.maximum(x.std(0),.15)
    train=(x-center)/scale
    mean=y.mean(0)
    if kind=='common':return lambda v:np.tile(mean,(len(v),1))
    if kind=='ridge':
        coef=np.linalg.solve(train.T@train+alpha*np.eye(x.shape[1]),train.T@(y-mean))
        return lambda v: mean+(v-center)/scale@coef
    def nearest(v):
        diff=cdist((v-center)/scale,train,'sqeuclidean')/(2*alpha**2*max(1,np.sum(x.std(0)>1e-12)))
        w=np.exp(-(diff-diff.min(1,keepdims=True)))
        return w@y/w.sum(1,keepdims=True)
    return nearest


def readout(rows,mode,kind,alpha):
    use=[r for r in rows if r['y'] is not None]
    stage='start' if mode=='start' else 'middle'
    x=np.stack([features(r,r['a1'],stage) for r in use])
    target=np.stack([r['growth'].ravel() if mode=='sub' else r['y'] for r in use])
    fn=fit_fn(x,target,kind,alpha)
    def predict(rows,mids):
        raw=fn(np.stack([features(r,mid,stage) for r,mid in zip(rows,mids)]))
        if mode!='sub':return raw
        proportion=mids/mids.sum(1,keepdims=True)
        return np.log((np.exp(raw.reshape(-1,3,2))*proportion[:,None,:]).sum(2))
    return predict


def loss(y,p):
    w=np.isclose(p,p.min(1,keepdims=True),atol=1e-10,rtol=0)
    selected=(w*y).sum(1)/w.sum(1)
    effect=(p-y);effect-=effect.mean(1,keepdims=True)
    correct=(w*np.isclose(y,y.min(1,keepdims=True),atol=1e-10,rtol=0)).sum(1)/w.sum(1)
    ctr=(p[:,1]-p[:,2])-(y[:,1]-y[:,2])
    return dict(regret=float(np.mean(selected-y.min(1))),accuracy=float(correct.mean()),
              centered_rmse=float(np.mean(effect**2)**.5),single_agent_diff_rmse=float(np.mean(ctr**2)**.5),
              single_agent_accuracy=float((.5+.5*np.sign(p[:,1]-p[:,2])*np.sign(y[:,1]-y[:,2])).mean()))


def select(train,mode,kinds):
    keys=sorted({r['key'] for r in train if r['y'] is not None})
    opts=[(k,a) for k in kinds for a in (RIDGE if k=='ridge' else WIDTH if k=='nn' else [0])]
    if len(keys)<2:return opts[len(opts)//2]
    scores=[]
    for kind,alpha in opts:
        all_y=[];all_p=[]
        for key in keys:
            tri=[r for r in train if r['key']!=key]
            te=[r for r in train if r['key']==key and r['y'] is not None]
            if not te:continue
            fn=readout(tri,mode,kind,alpha)
            all_p.extend(fn(te,np.stack([r['a1'] for r in te])))
            all_y.extend(r['y'] for r in te)
        s=loss(np.stack(all_y),np.stack(all_p))
        scores.append((round(s['regret'],10),s['centered_rmse']))
    return opts[min(range(len(opts)),key=lambda i:scores[i])]


def get_mids(tr,allte):
    x=np.stack([features(r,r['a0'],'start') for r in tr])
    change=np.stack([np.log(r['a1']/r['a0']) for r in tr])
    feature=np.stack([features(r,r['a0'],'start') for r in allte])
    est=fit_fn(x,change,'nn',1.)(feature)
    n0=np.stack([r['a0'] for r in allte])
    n1=np.stack([r['a1'] for r in allte])
    return dict(observed=n1,predicted=n0*np.exp(est),skip=n0*np.exp(change.mean(0)),start=n0)


def run(rows,only=None):
    records=[]
    selections=[]
    outer=sorted({r['key'] for r in rows})
    for scope in ['other_doses','other_systems']:
        for key in outer:
            if only is not None and key!=only:continue
            tr=[r for r in rows if (r['line']==key[0] and r['dose']!=key[1]) ] if scope=='other_doses' else [
                r for r in rows if r['line']!=key[0]]
            allte=[r for r in rows if r['key']==key]
            te=np.array([i for i,r in enumerate(allte) if r['y'] is not None])
            if not len(te):continue
            mids=get_mids(tr,allte)
            methods={}
            for mode,kinds,name in [('sub',['nn','ridge','common'],'sub'),('direct',['nn'],'nearest'),('direct',['ridge'],'ridge'),
                                     ('direct',['nn','ridge','common'],'direct'),('start',['ridge','nn','common'],'start_direct'),
                                     ('direct',['common'],'common')]:
                kind,alpha=select(tr,mode,kinds)
                fn=readout(tr,mode,kind,alpha)
                selections.append(dict(scope=scope,line=key[0],dose=key[1],model=name,kind=kind,alpha=alpha))
                for typ,values in mids.items():
                    if typ=='start' or (name in ('common','start_direct') and typ!='observed'):continue
                    pred=fn(allte,values)
                    methods[name if name in ('common','start_direct') else name+'_'+typ]=pred
                    if mode!='sub' or typ=='skip':continue
                    for neg in ['ratio','well']:
                        swapped=[]
                        for i,r in enumerate(allte):
                            idx=[k for k,q in enumerate(allte) if (q['sentinel']==r['sentinel'] and q['m']!=r['m'])
                                 ] if neg=='ratio' else [k for k,q in enumerate(allte) if q['m']==r['m'] and q['sentinel']!=r['sentinel']]
                            if not idx:swapped.append(np.full(3,np.nan));continue
                            fake=np.stack([r['a0']*values[k]/allte[k]['a0'] for k in idx])
                            swapped.append(fn([r]*len(idx),fake).mean(0))
                        methods[name+'_'+typ+'_swap_'+neg]=np.stack(swapped)
            for ix in te:
                r=allte[ix]
                if not np.isfinite([v[ix] for v in methods.values()]).all():continue
                records.append(dict(scope=scope,line=r['line'],dose=r['dose'],mix=(1+r['m'])*.25,sentinel=r['sentinel'],
                         y=r['y'].tolist(),area=r['area'].tolist(),d0=r['a0'].tolist(),d14=r['a1'].tolist(),
                         predicted_d14=mids['predicted'][ix].tolist(),pred={k:v[ix].tolist() for k,v in methods.items()}))
    return records,selections


def main():
    rows=extract()
    rec,choice=run(rows)
    report={}
    for scope in ['other_doses','other_systems']:
        report[scope]={}
        for line in ['all',*CALIBRATION]:
            data=[r for r in rec if r['scope']==scope and (line=='all' or r['line']==line)]
            groups=sorted({(r['line'],r['dose'],r['mix']) for r in data})
            scores={}
            for name in data[0]['pred']:
                per=[]
                for key in groups:
                    rr=[r for r in data if (r['line'],r['dose'],r['mix'])==key]
                    per.append(loss(np.array([r['y'] for r in rr]),np.array([r['pred'][name] for r in rr])))
                scores[name]={k:float(np.mean([s[k] for s in per])) for k in per[0]}
            report[scope][line]=dict(rotation_count=len(data),actual_menus=len(groups),scores=scores)
    Path('predictions.json').write_text(json.dumps(rec,allow_nan=False))
    Path('scores.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    Path('selected.json').write_text(json.dumps(choice,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
