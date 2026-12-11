import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from src.world.data import Archive
from src.world.evaluation import baseline_features, evaluate
from src.world.training import load_experiment


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def standardize(x, train):
    return (x-x[train].mean(0))/x[train].std(0, unbiased=False).clamp_min(1e-5)


def center(x, compensate=False):
    n = x.shape[1]
    return (x-x.mean(1, keepdim=True)) * ((n/(n-1))**.5 if compensate else 1)


def rmse(x, y):
    return (x-y).square().mean(-1).sqrt()


def energy(a, b):
    return (2*torch.cdist(a,b).mean((1,2))-torch.cdist(a,a).mean((1,2))-torch.cdist(b,b).mean((1,2)))/a.shape[-1]**.5


def marginal(a, b, y):
    n = y.shape[1]
    return (torch.cdist(a,y).mean((1,2))+torch.cdist(b,y).mean((1,2))-torch.cdist(a,b).mean((1,2))
            -torch.cdist(y,y).mean((1,2))*n/(n-1))/y.shape[-1]**.5


def candidates(x, y, train, kind, seed):
    x = standardize(x.double(), train)
    y = y.double()
    offset = y[train].mean(0)
    target = y[train]-offset
    if kind in ('ridge', 'krr'):
        distance = torch.cdist(x,x[train]).square()
        scale = distance[train][distance[train]>0].median().item()
        factors = (0.25,1,4) if kind == 'krr' else (1,)
        for factor in factors:
            k = torch.exp(-distance/(scale*factor)) if kind=='krr' else x@x[train].T
            for alpha in (.001,.01,.1,1,10,100):
                yield f'{factor}:{alpha}', (k@torch.linalg.solve(k[train]+alpha*torch.eye(len(train)),target)+offset).float(), None
        return
    torch.manual_seed(seed)
    x, y = x.float(), y.float()
    model = nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,y.shape[1]))
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    curve=[]
    for step in range(1,241):
        opt.zero_grad()
        loss = (model(x[train])-y[train]).square().mean()
        loss.backward()
        opt.step()
        if step in (40,80,160,240):
            curve.append({'step':step,'train_mse':loss.item()})
            yield str(step), model(x).detach(), {'curve':list(curve),'parameters':sum(p.numel() for p in model.parameters()),'state':{k:v.detach().clone() for k,v in model.state_dict().items()}}


def run(root, out, seed):
    start=time.perf_counter()
    data=root/'data/endpoint.npz'; checkpoint=root/f'seed_{seed}/endpoint.pt'
    model, payload, stats=load_experiment(checkpoint,'cpu')
    model.world.freeze_representation()
    archive=Archive(data,'endpoint')
    assert archive.species=='abstract' and payload['archive_hash']==sha(data)
    split={role:archive.indices(role) for role in ('train','val','test')}
    train,val,test=(split[role] for role in ('train','val','test'))
    batch=archive.batch(np.arange(archive.n),stats,'cpu',24,np.random.default_rng(seed))
    source,target,condition=(batch[k] for k in ('source','target','condition'))
    assert source['observed'].all() and target['observed'].all()
    x,y=source['x'],target['x']; sm,ym=x.mean(1),y.mean(1)
    w=model.world
    with torch.no_grad():
        zs=w.normalize(w.encode(source)); zy=w.normalize(w.encode(target)); zm=zy.mean(1)
        anchor,memory=w.condition_on(source,model.action(condition),model.reference(condition),model.source_kind)
    covariates=baseline_features(batch,source=False)
    context=source['context']
    base=torch.cat((context,covariates),dim=1)
    rna=torch.cat((sm,base),dim=1)
    latent=torch.cat((zs.mean(1),base),dim=1)
    fit=x[train].flatten(0,1); pca_mean=fit.mean(0)
    _,_,axes=torch.linalg.svd(fit-pca_mean,full_matrices=False)
    pca=torch.cat(((sm-pca_mean)@axes[:12].T,base),dim=1)
    records=[]; selections={}

    def write_arm(name,pred,category,cloud=None,cross=None):
        err=rmse(pred,ym)
        metric=energy(cloud,y) if cloud is not None else None
        distribution=marginal(cloud,cross,y) if cross is not None else None
        for i in test:
            records.append({'seed':seed,'arm':name,'category':category,'row':int(i),'condition':str(archive.data['condition_id'][i]),
                            'mean_rmse':err[i].item(),'energy':metric[i].item() if metric is not None else None,
                            'marginal_energy':distribution[i].item() if distribution is not None else None})

    for name,features,kind,space in [('S01',rna,'ridge','rna'),('S02',rna,'krr','rna'),('S03',rna,'mlp','rna'),
            ('S04',pca,'ridge','rna'),('S05',latent,'ridge','rna'),('S06',latent,'krr','rna'),('S07',latent,'ridge','latent'),
            ('S08',latent,'mlp','latent'),('source_free',base,'ridge','rna'),('context_only',context,'ridge','rna'),
            ('refit_no_condition',torch.cat((sm,context),1),'ridge','rna')]:
        scores=[]; best=None
        for hyper,pred,extra in candidates(features,ym if space=='rna' else zm,train,kind,seed):
            with torch.no_grad(): decoded=pred if space=='rna' else w.decode(pred)
            score=rmse(decoded[val],ym[val]).mean().item()
            scores.append({'hyper':hyper,'val_rmse':score})
            if best is None or score<best[0]: best=(score,hyper,decoded,extra)
        elapsed=time.perf_counter()-start
        extra=best[3]
        if extra:
            torch.save(extra.pop('state'),out/f'{name}_seed_{seed}.pt')
        selections[name]={'selected':best[1],'trial_scores':scores,'training':extra,'elapsed_since_start_seconds':elapsed}
        write_arm(name,best[2],'predictor')

    with torch.no_grad():
        generator=torch.Generator().manual_seed(seed+910)
        noise=torch.randn((archive.n,24,w.config.latent),generator=generator)
        second=torch.randn(noise.shape,generator=generator)
        flow_raw=w.flow.sample(memory,24,6,noise); flow_raw2=w.flow.sample(memory,24,6,second)
        flow,flow2=center(flow_raw,True),center(flow_raw2,True)
        actual=center(zy); train_pool=actual[train].flatten(0,1)
        cov=torch.cov(train_pool.T)+1e-6*torch.eye(train_pool.shape[-1]); root_cov=torch.linalg.cholesky(cov)
        n=len(train_pool)
        empirical=[center(train_pool[torch.randint(n,(archive.n,24),generator=generator)],True) for _ in range(2)]
        write_arm('S09',w.decode(anchor),'predictor')
        write_arm('persistence',sm,'predictor')
        write_arm('train_mean',ym[train].mean(0).expand_as(ym),'predictor')
        write_arm('persistence_mean_shift',sm+(ym-sm)[train].mean(0),'predictor')
        for name,r,s in [('anchor_only',torch.zeros_like(flow),torch.zeros_like(flow2)),('gaussian',center(noise@root_cov.T,True),center(second@root_cov.T,True)),
                         ('empirical',*empirical),('S10',flow,flow2),('flow_iid',flow_raw,flow_raw2)]:
            first=w.decode(anchor[:,None]+r); cross=w.decode(anchor[:,None]+s)
            write_arm(name,first.mean(1),'shape',first,cross)
        oracles={'O1':w.decode(zy),'O2':w.decode(zm)[:,None],'O3':w.decode(zm[:,None]+actual),
                 'O4':w.decode(anchor[:,None]+actual),'O5':w.decode(zm[:,None]+flow)}
        torch.testing.assert_close(oracles['O1'],oracles['O3'],atol=2e-6,rtol=2e-6)
        for name,cloud in oracles.items(): write_arm(name,cloud.mean(1),'oracle')
        legacy=evaluate(checkpoint,data,'cpu',seed,cap=24,draws=24,steps=6)
        (out/f'legacy_seed_{seed}.json').write_text(json.dumps(legacy,indent=2,allow_nan=False)+'\n')
    result={'experiment':'R2.1','seed':seed,'data_sha256':sha(data),'checkpoint_sha256':sha(checkpoint),
            'representation_sha256':sha(root/f'seed_{seed}/representation.pt'),'seconds':time.perf_counter()-start,
            'neural_model_parameters':sum(p.numel() for p in model.parameters()),'peak_gpu_bytes':None,
            'fit_history':payload['history'],'train_config':payload['train_config'],'selections':selections,'records':records,
            'latent_rmse':{str(i):rmse(anchor,zm)[i].item() for i in test},'decoder_frozen':all(not p.requires_grad for p in w.decoder.parameters())}
    (out/f'seed_{seed}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return archive, result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,17,29])
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    records=[]
    for seed in args.seeds:
        archive,result=run(args.parent,args.out,seed); records.extend(result['records'])
        print(seed,round(result['seconds'],3),flush=True)
    for name,value in [('split_manifest',[{'row':i,'split':str(archive.splits[i]),'condition':str(archive.data['condition_id'][i]),'group':str(archive.groups[i])} for i in range(archive.n)]),
                       ('gene_manifest',archive.features.tolist())]:
        (args.out/f'{name}.json').write_text(json.dumps({'scope':'R2.1 abstract','items':value},indent=2)+'\n')
    with (args.out/'rows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


if __name__=='__main__': main()
