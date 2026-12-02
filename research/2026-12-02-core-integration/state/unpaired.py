"""Integrate independently measured window means through the production static-training entry point."""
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
from src.world.training import TrainConfig, pretrain, read, load_world


def main():
    original=HERE.parents[1]/'2026-12-02-unpaired-training'
    with np.load(original/'fly.npz',allow_pickle=False) as f:
        x,lib,age,a,genes,degree,ages=[f[k] for k in ('x','lib','age','a','genes','degree','ages')]
    windows=(('exp3',1),('exp3',2),('exp10',0),('exp10',1),('exp10',2))
    paths=((1,2),(2,3),(1,3))
    def group(name,t):
        return x[(lib==name)&(age==ages[t])]
    means=a.mean(1)
    center=a.mean((0,1));scale=a.std((0,1)).clip(.05)
    prototypes=(means-center)/scale
    score={};arrays={'truth':np.stack([[group(g,f).mean(0) for _,f in paths] for g in ('exp3','exp10')])}
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        for seed in (7,29):
            rng=np.random.default_rng(seed)
            train=[rng.choice(group('exp1',w),93,replace=False) for w in range(3)]
            # One technical dev population, fixed iteration budget and one evaluation at the end.
            all_rows=np.stack([*train,group('exp3',1)[:93],group('exp10',1)[:93]])
            labels=np.array(['04-08','08-12','12-16','08-12','08-12'])
            perm=np.arange(len(genes))
            for block in np.array_split(np.argsort(degree,kind='stable'),6):
                order=rng.permutation(block)
                perm[order]=np.roll(order,1)
            for arm in ('absent','true','wrong_window','wrong_graph'):
                refs=prototypes[::-1] if arm=='wrong_window' else prototypes[:,perm] if arm=='wrong_graph' else prototypes
                mask=np.zeros((5,len(genes)),bool);mask[:3]=arm!='absent'
                target=np.zeros_like(mask,dtype='f4');target[:3]=refs
                data=dict(source_x=all_rows,source_valid=np.ones((5,93),bool),source_observed=np.ones((5,len(genes)),bool),
                    expression_unit='log1p_normalized',feature_names=genes,species='Drosophila melanogaster',observation_unit='cell',
                    group_id=np.array(['exp1']*3+['exp3','exp10']),source_id=np.array(['RNA_train_'+w for w in ages[:3]]+['RNA_dev','RNA_test']),
                    split=np.array(['train']*3+['val','test']),source_stratum=labels,group_aux_stratum=labels,
                    group_aux_source_id=np.array(['ATAC:'+w for w in ages[:3]]+['','']),group_aux_names=genes,
                    group_aux_x=target,group_aux_mask=mask)
                np.savez_compressed(path/'input.npz',**data)
                archive=Archive(path/'input.npz','static')
                assert archive.paired_dim==0 and 'paired' not in archive.batch([0],GeneStats.fit(archive),'cpu')['source']
                config=WorldConfig.small(len(genes),groups=8,width=32,heads=4,latent=24,encoder_depth=1,flow_depth=1,
                           context_depth=1,decoder_depth=1,group_aux_dim=len(genes),paired_prediction_weight=1.)
                cfg=TrainConfig(steps=60,batch=3,cap=32,eval_every=60,lr=.002,seed=seed,paired_weight=0.,
                                spatial_weight=0.,relation_weight=0.,structure_weight=0.)
                pretrain(path/'input.npz',path/'model.pt',cfg,world_config=config)
                packed=read(path/'model.pt')
                model=load_world(packed,'cpu').eval()
                stats=GeneStats(**packed['stats'])
                def state(values):
                    with torch.no_grad():
                        xx=torch.as_tensor(values,dtype=torch.float32).unsqueeze(0)
                        obs=torch.ones_like(xx,dtype=torch.bool);valid=torch.ones(xx.shape[:2],dtype=torch.bool)
                        z=model.encode(dict(x=stats.transform(xx,obs),observed=obs,valid=valid))
                        return z.mean(1)[0].numpy()
                def decode(z):
                    with torch.no_grad():
                        return stats.inverse(model.decoder(torch.as_tensor(z,dtype=torch.float32))).numpy()
                zt=np.array([state(v) for v in train])
                origin=zt[:-1].astype(float);change=np.diff(zt.astype(float),axis=0)
                design=origin-origin.mean(0)
                b=design.T@np.linalg.solve(design@design.T+np.eye(len(origin)),change-change.mean(0))
                prediction=[]
                for g in ('exp3','exp10'):
                    forecasts=[]
                    for s,t in paths:
                        curr=group(g,s);z0=state(curr);z=z0.copy()
                        for _ in range(t-s):
                            z=z+change.mean(0)+(z-origin.mean(0))@b
                        forecasts.append(curr.mean(0)+decode(z)-decode(z0))
                    prediction.append(forecasts)
                tag=f'{arm}_{seed}'
                pred=np.array(prediction)
                queries=np.stack([state(group(g,i)) for g,i in windows])
                with torch.no_grad():
                    projected=model.population.rna_to_paired(torch.from_numpy(queries)).numpy()
                distance=np.mean((projected[:,None]-prototypes[None])**2,axis=-1)
                wanted=np.array([i for _,i in windows])
                hit=distance.argmin(1)==wanted
                arrays[tag]=pred;arrays[tag+'_aux']=projected
                score[tag]=dict(correct_window=int(hit.sum()),queries=5,stage_predictions=distance.argmin(1).tolist(),
                                auxiliary_rmse=float(np.sqrt(np.mean((projected-prototypes[wanted])**2))),
                                future_by_library_path=np.sqrt(np.mean((pred-arrays['truth'])**2,axis=-1)).tolist())
                print(tag,score[tag]['correct_window'],flush=True)
    arrays['persistence']=np.stack([[group(g,s).mean(0) for s,_ in paths] for g in ('exp3','exp10')])
    arrays['prototypes']=prototypes;arrays['window_ids']=wanted
    np.savez_compressed(HERE/'unpaired-predictions.npz',**arrays)
    (HERE/'unpaired-results.json').write_text(json.dumps(dict(arms=score,paths=paths,
            libraries=['exp3','exp10'],windows=windows),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
