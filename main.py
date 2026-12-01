"""CLI orchestration. Biological state logic lives only in src/world/."""
import argparse
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from src.world.training import TrainConfig,pretrain,fit_endpoint,model_config,read,load_world
from src.world.evaluation import evaluate
from src.world.inference import predict,predict_spatial
from src.world.data import Archive


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def parser():
    p=argparse.ArgumentParser(description='LatentCellWorld v5: observed-state + action-conditioned endpoint world model')
    sp=p.add_subparsers(dest='command',required=True)
    def runtime(q):
        q.add_argument('--device',default='cpu'); q.add_argument('--seed',type=int,default=7)
    def training(q):
        for key,field in TrainConfig.__dataclass_fields__.items():
            choices={'precision':['fp32','bf16','fp16'],'spatial_mode':['real','shuffle','off']}.get(key)
            q.add_argument('--'+key.replace('_','-'),type=type(field.default),default=field.default,choices=choices)
    q=sp.add_parser('audit'); q.add_argument('--data',required=True); q.add_argument('--kind',choices=['static','endpoint','query'],required=True)
    q=sp.add_parser('prepare'); q.add_argument('--manifest',required=True); q.add_argument('--out',required=True)
    q=sp.add_parser('featurize'); q.add_argument('--compounds',required=True); q.add_argument('--out',required=True)
    q.add_argument('--bits',type=int,default=2048); q.add_argument('--radius',type=int,default=2)
    q=sp.add_parser('pretrain'); training(q); q.add_argument('--data',required=True); q.add_argument('--out',required=True)
    q.add_argument('--small',action='store_true'); q.add_argument('--preset',choices=['small','base','large'],default='base'); q.add_argument('--config')
    q=sp.add_parser('fit'); training(q); q.add_argument('--data',required=True); q.add_argument('--parent',required=True); q.add_argument('--out',required=True)
    q=sp.add_parser('evaluate'); runtime(q); q.add_argument('--data',required=True); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True)
    q.add_argument('--reference-data'); q.add_argument('--split',choices=['val','test'],default='test'); q.add_argument('--cap',type=int,default=64)
    q.add_argument('--draws',type=int,default=64); q.add_argument('--steps',type=int,default=12)
    for command in ('predict','spatial'):
        q=sp.add_parser(command); runtime(q); q.add_argument('--query',required=True); q.add_argument('--checkpoint',required=True); q.add_argument('--out',required=True)
        if command=='predict': q.add_argument('--draws',type=int,default=128); q.add_argument('--steps',type=int,default=12)
        else: q.add_argument('--allow-experimental',action='store_true')
    q=sp.add_parser('screen'); runtime(q); q.add_argument('--query',required=True); q.add_argument('--checkpoints',nargs='+',required=True)
    q.add_argument('--goal',required=True); q.add_argument('--out',required=True); q.add_argument('--draws',type=int,default=64)
    q.add_argument('--steps',type=int,default=12); q.add_argument('--repeats',type=int,default=4); q.add_argument('--beta',type=float,default=1.)
    q=sp.add_parser('inspect'); q.add_argument('--checkpoint'); q.add_argument('--genes',type=int,default=2000); q.add_argument('--preset',choices=['small','base','large'],default='base')
    q=sp.add_parser('smoke'); runtime(q); q.add_argument('--out',required=True); q.add_argument('--pretrain-steps',type=int,default=12); q.add_argument('--fit-steps',type=int,default=24)
    return p


def main():
    a=parser().parse_args(); cmd=a.command
    if cmd=='audit':
        data=Archive(a.data,a.kind)
        result={'rows':data.n,'genes':data.genes,'schema':data.schema(),'provenance':data.provenance_audit}
        if a.kind!='query': result['split_counts']={s:len(data.indices(s)) for s in ('train','val','test')}
    elif cmd=='prepare':
        from src.world.adapters import prepare_archive
        result=prepare_archive(a.manifest,a.out)
    elif cmd=='featurize':
        from src.drug.chemistry import featurize_compounds
        payload=json.loads(Path(a.compounds).read_text()); records=payload if isinstance(payload,list) else payload['compounds']
        vocab=None if isinstance(payload,list) else payload.get('target_vocabulary')
        arrays=featurize_compounds(records,n_bits=a.bits,radius=a.radius,target_vocabulary=vocab)
        path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(path,**arrays)
        result={'rows':len(records),'action_version':str(arrays['action_version'].item()),'structure_dim':a.bits,'output':str(path)}
    elif cmd in ('pretrain','fit'):
        cfg=TrainConfig(**{k:getattr(a,k) for k in TrainConfig.__dataclass_fields__})
        if cmd=='pretrain':
            from src.world.config import WorldConfig
            archive=Archive(a.data,'static'); wc=model_config(archive,a.small or a.preset=='small')
            if a.preset=='large' and not a.small:
                wc=WorldConfig.large(archive.genes,context_dim=archive.context_dim,paired_dim=archive.paired_dim)
                if archive.gene_groups is not None: wc=replace(wc,groups=int(archive.gene_groups.max())+1)
                if 'program_matrix' in archive.data: wc=replace(wc,groups=archive.data['program_matrix'].shape[1])
            if a.config: wc=replace(wc,**json.loads(Path(a.config).read_text()))
            result=pretrain(a.data,a.out,cfg,world_config=wc)
        else: result=fit_endpoint(a.data,a.parent,a.out,cfg)
    elif cmd=='evaluate':
        result=evaluate(a.checkpoint,a.data,a.device,a.seed,a.cap,a.draws,a.steps,a.split,reference_data=a.reference_data)
        write_json(a.out,result); result={k:v for k,v in result.items() if k!='records'}
    elif cmd=='predict': result=predict(a.checkpoint,a.query,a.out,a.device,a.seed,a.draws,a.steps)
    elif cmd=='spatial': result=predict_spatial(a.checkpoint,a.query,a.out,a.device,a.seed,a.allow_experimental)
    elif cmd=='screen':
        from src.drug.screening import screen
        result=screen(a.checkpoints,a.query,a.goal,a.out,a.device,a.seed,a.draws,a.steps,a.repeats,a.beta)
        result={k:v for k,v in result.items() if k!='records'}|{'rows':len(result['records'])}
    elif cmd=='inspect':
        from src.world import LatentWorld,WorldConfig
        if a.checkpoint:
            p=read(a.checkpoint); world=load_world(p,'cpu'); result={'stage':p['stage'],'schema':p['schema'],'data_status':p.get('data_status')}
        else:
            world=LatentWorld(getattr(WorldConfig,a.preset)(a.genes)); result={}
        result.update(config=world.config.to_dict(),parameters=world.parameter_counts())
    elif cmd=='smoke':
        from validation.synthetic import make
        from src.drug.screening import screen
        directory=make(a.out,a.seed)
        cfg=TrainConfig(steps=a.pretrain_steps,batch=4,cap=24,lr=.001,seed=a.seed,device=a.device,eval_every=max(1,a.pretrain_steps//3),flow_steps=4)
        h1=pretrain(directory/'static.npz',directory/'representation.pt',cfg,small=True)
        h2=fit_endpoint(directory/'endpoint.npz',directory/'representation.pt',directory/'endpoint.pt',replace(cfg,steps=a.fit_steps,eval_every=max(1,a.fit_steps//3)))
        report=evaluate(directory/'endpoint.pt',directory/'endpoint.npz',a.device,a.seed,cap=24,draws=24,steps=6)
        write_json(directory/'evaluation.json',report)
        pred=predict(directory/'endpoint.pt',directory/'query.npz',directory/'predictions.npz',a.device,a.seed,draws=24,steps=6)
        goal={'mode':'signed_effect','weights':{'g00':1.,'g01':-1.}}
        write_json(directory/'goal.json',goal)
        ranking=screen([directory/'endpoint.pt'],directory/'query.npz',goal,directory/'ranking.json',a.device,a.seed,draws=24,steps=6,repeats=2)
        result={'synthetic_only':True,'pretrain':h1,'fit':h2,'evaluation':{k:v for k,v in report.items() if k!='records'},'predict':pred,'screen_rows':len(ranking['records'])}
        write_json(directory/'receipt.json',result)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__': main()
