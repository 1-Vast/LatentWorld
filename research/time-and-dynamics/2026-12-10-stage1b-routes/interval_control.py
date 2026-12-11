"""Low-capacity interval-map controls in common, directly observed gene coordinates."""
import argparse
from pathlib import Path
import json
import numpy as np


def main(data, output):
    output.mkdir(parents=True,exist_ok=True)
    keys='split group_id source_x target_x source_valid target_valid source_observed target_observed background_id trajectory_id step_index elapsed_hours source_time_hours source_id target_id feature_names'.split()
    with np.load(data) as f: a={k:f[k] for k in keys}
    train=a['split']=='train'; studies=sorted(set(a['background_id'])); assert len(studies)==2
    genes=np.flatnonzero((a['source_observed'][train]&a['target_observed'][train]).all(0));rng=np.random.default_rng(406); genes=np.sort(rng.choice(genes,32,replace=False)); levels=[.1,.3,.5,.7,.9]
    def quant(side):
        return np.stack([np.quantile(x[m][:,genes],levels,axis=0).T.reshape(-1) for x,m in zip(a[side+'_x'],a[side+'_valid'])])
    x,y=quant('source'),quant('target');t=a['source_time_hours']/24;h=a['elapsed_hours']/24;study=a['background_id'];g=a['group_id']; role=a['split'];assert not(set(g[train])&set(g[role=='test']))
    edge=np.arange(len(x)); triples=[]
    for s in np.unique(a['trajectory_id']):
        ix=edge[a['trajectory_id']==s];ix=ix[np.argsort(a['step_index'][ix])];assert np.all(a['target_id'][ix[:-1]]==a['source_id'][ix[1:]]);triples.extend(zip(ix[:-1],ix[1:]))
    pairs=np.array(triples); weights={};preds={};report={}; pergroup=lambda e,ids:{str(v):float(e[g[ids]==v].mean()) for v in np.unique(g[ids])}
    def fit(ids,ends,duration,mode,alpha,tag):
        group=np.array([f'{s}/{v}' for s,v in zip(study[ids],g[ids])]); w=np.array([1/(np.sum(group==u)*len(np.unique(group[study[ids]==s]))) for s,u in zip(study[ids],group)]); w=w/w.sum(); mean=w@x[ids]; scale=np.maximum(np.sqrt(w@((x[ids]-mean)**2)),.15)
        def features(z,rows,dt):
            const=np.column_stack((np.ones(len(z)),np.log1p(t[rows]),np.log1p(dt)))
            source=rows; v=(z-mean)/scale/np.sqrt(z.shape[1]); f=np.c_[const,v];return np.c_[f,study[source]==studies[1]] if mode=='joint-context' else f
        f=features(x[ids],ids,duration); yy=y[ends]-x[ids]; coef=np.linalg.solve((f.T*w)@f+alpha*np.eye(f.shape[1]),(f.T*w)@yy);weights[tag+'_coef']=coef;weights[tag+'_scale']=scale;weights[tag+'_mean']=mean
        def step(z,i,dt):return np.sort((z+features(z,i,dt)@coef).reshape(-1,len(genes),len(levels)),axis=2).reshape(z.shape)
        return step
    for cohort in studies:
        for mode in ('single','joint','joint-context','other'):
            for path in ('open','direct'):
                def run(alpha,sp):
                    mask=train.copy(); mask&=(study==cohort) if mode=='single' else ((study!=cohort) if mode=='other' else True)
                    first,last=pairs[(role[pairs[:,0]]==sp)&(study[pairs[:,0]]==cohort)].T
                    key=f'{cohort}_{mode}_{path}_{sp}_{alpha}'
                    if path=='direct':
                        i,j=pairs[mask[pairs[:,0]]].T; fn=fit(i,j,h[i]+h[j],mode,alpha,key); p=fn(x[first],first,h[first]+h[last]);
                    else:
                        i=edge[mask];fn=fit(i,i,h[i],mode,alpha,key);mid=fn(x[first],first,h[first]);p=fn(mid,last,h[last]);
                    err=np.sqrt(((p-y[last])**2).mean(1));scores=pergroup(err,first);preds[key]=p;return float(np.mean(list(scores.values()))),scores
                grid=(.0003,.003,.03,.3); dev=[run(v,'val')[0] for v in grid];alpha=grid[np.argmin(dev)];score,groups=run(alpha,'test');report[f'{cohort}/{mode}/{path}']=dict(score=score,groups=groups,dev=dev,alpha=alpha)
    np.savez_compressed(output/'weights.npz',**weights);np.savez_compressed(output/'predictions.npz',**preds,genes=genes,levels=levels,pairs=pairs);(output/'summary.json').write_text(json.dumps(report,indent=2));print('done',len(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('output',type=Path);a=p.parse_args();main(a.data,a.output)
