"""Fit the production transformer on the authors' real matched RNA/motif panel."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from src.world.config import WorldConfig
from src.world.data import Archive, GeneStats
from src.world.progress import ProgressHead
from src.world.training import TrainConfig, pretrain, read, load_world

PREVIOUS=HERE.parents[1]/'2026-12-02-staged-world'


def ridge(x,y,anchors,test):
    s=x[anchors].std(0).clip(.1)
    xm=x[anchors].mean(0)
    xx=(x[anchors]-xm)/s
    b=np.linalg.solve(xx.T@xx+100*np.eye(xx.shape[1]),xx.T@(y[anchors]-y[anchors].mean(0)))
    return y[anchors].mean(0)+(x[test]-xm)/s@b


def main():
    with np.load(PREVIOUS/'pretrain/data/dynavelo_motif.npz') as p:
        x,y,split,group,genes,names=(p[k] for k in ('x','a','split','group','gene','feature'))
    anchors=np.random.default_rng(370).choice(np.flatnonzero(split=='train'),102,replace=False)
    y=(y-y[split=='train'].mean(0))/y[split=='train'].std(0).clip(.1)
    folds=np.where(split=='dev','val',split)
    test=split=='test'
    predictions=dict(observed=y[test],constant=np.zeros_like(y[test]),direct=ridge(x,y,anchors,test))
    config=WorldConfig.small(x.shape[1],groups=12,width=32,heads=4,latent=24,encoder_depth=1,
                             context_depth=1,flow_depth=1,decoder_depth=1,paired_dim=y.shape[1],paired_prediction_weight=1.)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        for mode in ('true','shuffled','no_labels'):
            vals=np.zeros_like(y);mask=np.zeros_like(y,dtype=bool)
            if mode!='no_labels':
                mask[anchors]=True
                vals[anchors]=y[anchors if mode=='true' else np.roll(anchors,1)]
            n=16
            assert (folds.reshape(-1,n)==folds[::n,None]).all()
            archive=path/'source.npz'
            np.savez_compressed(archive,source_x=x.reshape(-1,n,x.shape[1]),
                    source_valid=np.ones((len(x)//n,n),bool),source_observed=np.ones((len(x)//n,x.shape[1]),bool),
                    feature_names=genes,expression_unit='log1p_normalized',species='mouse',observation_unit='cell',
                    source_id=np.array([f'block{i}' for i in range(len(x)//n)]),group_id=group[::n],split=folds[::n],
                    paired_x=vals.reshape(-1,n,len(names)),paired_mask=mask.reshape(-1,n,len(names)),paired_names=names)
            a=Archive(archive,'static')
            for seed in (7,29):
                train=TrainConfig(steps=80,batch=4,cap=n,lr=.001,eval_every=80,seed=seed,
                                  spatial_weight=0,paired_weight=0,relation_weight=0,structure_weight=0)
                pretrain(archive,path/'model.pt',train,world_config=config)
                ck=read(path/'model.pt')
                model=load_world(ck,'cpu').eval()
                z=[]
                with torch.no_grad():
                    for ix in np.array_split(np.arange(a.n),24):
                        batch=a.batch(ix,GeneStats(**ck['stats']),'cpu')['source']
                        z.append(model.encode({'x':batch['x'],'observed':batch['observed'],'valid':batch['valid']}).reshape(-1,24))
                    latent=torch.cat(z)
                    predictions[f'{mode}_{seed}']=model.population.rna_to_paired(latent[test]).numpy()
                    predictions[f'probe_{mode}_{seed}']=ridge(latent.numpy(),y,anchors,test)
                print(mode,seed,flush=True)
    score={k:float(np.sqrt(np.mean((p-y[test])**2))) for k,p in predictions.items() if k!='observed'}
    clocks={}
    for name in ('Cuomo','Jerber','CuomoCells','JerberCells'):
        with np.load(PREVIOUS/f'tau/{name}-predictions.npz') as f:
            v=f['raw']
            cells=v.shape[-2] if v.ndim==4 else 1
            v=v.reshape(-1,cells,v.shape[-1])
            h=ProgressHead.load(PREVIOUS/f'tau/{name}-head.npz',level='cell' if cells>1 else 'population')
            out=h.summarize(v,np.isfinite(v),np.ones(v.shape[:2],bool),h.genes)
            clocks[name]=dict(populations=len(v),max_error=float(np.max(np.abs(
                np.column_stack((out['mean'],out['variance']))-f['test_time'].reshape(-1,2)))))
    np.savez_compressed(HERE/'motif-predictions.npz',**predictions)
    (HERE/'motif-results.json').write_text(json.dumps(dict(scores=score,progress=clocks),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
