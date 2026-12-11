"""Matched anchor-only fits and historical objective gradients on abstract fixtures."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.drug.action import ActionConfig
from src.drug.model import ConditionedExperiment
from src.world.blocks import masked_mean
from src.world.data import Archive, GeneStats
from src.world.objectives import endpoint_loss
from src.world.training import load_experiment, load_world, read
from synthetic_attribution import sha


def select(mapping, rows):
    return {key: select(value, rows) if isinstance(value, dict) else value[rows]
            for key, value in mapping.items()}


def gradient_probe(model, batch):
    world = model.world
    model.train()
    world.freeze_representation()
    condition = batch['condition']
    total, terms = endpoint_loss(world, batch['source'], batch['target'], model.action(condition),
                                 null_action=model.reference(condition), spatial_mode='off')
    modules = {'transition': world.transition, 'action_encoder': model.action_encoder,
               'program_action': world.transition.self_action, 'residual': world.transition.self_residual,
               'flow':world.flow, 'decoder':world.decoder}
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    vectors = {}
    norms = {}
    names_by_module = {label:{id(p) for p in module.parameters()} for label,module in modules.items()}
    for name, loss in {**terms,'total':total}.items():
        gradients = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True, retain_graph=True)
        vectors[name] = torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                                    for p,g in zip(params.values(), gradients) if id(p) in names_by_module['transition']])
        norms[name] = {key: float(sum(float(g.square().sum()) for p,g in zip(params.values(),gradients)
                                      if g is not None and id(p) in ids)**0.5)
                       for key,ids in names_by_module.items()}
    cosine = {f'{a}/{b}': float(nn.functional.cosine_similarity(vectors[a],vectors[b],dim=0))
              for a,b in [('mean','expression'),('mean','variance'),('expression','variance')]}
    model.zero_grad(set_to_none=True)
    total.backward()
    snapshot = {name: p.detach().clone() for name,p in params.items()}
    torch.optim.AdamW(params.values(),lr=1e-3).step()
    update = {key: sum(float((p.detach()-snapshot[name]).square().sum()) for name,p in params.items()
                       if id(p) in ids)**0.5 for key,ids in names_by_module.items()}
    return {'loss': {name:float(value.detach()) for name,value in {**terms,'total':total}.items()},
            'gradient_norms':norms,'transition_gradient_cosines':cosine,'one_adamw_step_l2':update,
            'decoder_frozen': all(not p.requires_grad for p in world.decoder.parameters())}


def refit(parent, archive, seed, arm, information, steps, out):
    started = perf_counter()
    torch.manual_seed(seed)
    world = load_world(parent,'cpu')
    world.freeze_representation()
    model = ConditionedExperiment(world, ActionConfig(archive.action_blocks,dim=world.config.action_dim,heads=4,depth=3))
    ids = {k:archive.indices(k) for k in ('train','val','test')}
    batch = archive.batch(np.arange(archive.n),GeneStats(**parent['stats']),'cpu',24,np.random.default_rng(seed))
    source,target,condition = (batch[key] for key in ('source','target','condition'))
    valid = source['valid']
    with torch.no_grad():
        z = world.normalize(world.encode(source)).masked_fill(~valid[...,None],0)
        target_z = masked_mean(world.normalize(world.encode(target)),target['valid'])
        target_x = masked_mean(target['x'],target['valid'])
    if information in ('source_free', 'context_only'):
        train_center = masked_mean(z,valid)[ids['train']].mean(0)
        z = train_center.expand_as(z).masked_fill(~valid[...,None],0)
    action_dim, width, latent = world.config.action_dim, world.config.width, world.config.latent
    simple = nn.Sequential(nn.Linear(latent+width+action_dim,width),nn.SiLU(),nn.Linear(width,latent))
    head = world.transition if arm == 'original' else simple
    active_modules = (model.action_encoder,world.population.context,head)
    params = [p for module in active_modules for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=0.001)
    rng = np.random.default_rng(seed)

    def predict(rows):
        state = z[rows]
        observed = valid[rows]
        features = select(condition, rows)
        if information in ('no_action', 'context_only'):
            features = {**features, 'features': {k: torch.zeros_like(v) for k, v in features['features'].items()},
                        'intensity': torch.ones_like(features['intensity'])}
        reference = model.reference(features)
        action = model.action(features)
        context = world.population.context(source['context'][rows],source['context_mask'][rows],(len(rows),width),state)
        if arm == 'original':
            return head(state,observed,action,reference,context=context,source_kind=model.source_kind)['mean']
        center = masked_mean(state,observed)
        actual = torch.cat((center,context,action.mean(1)),dim=-1)
        vehicle = torch.cat((center,context,reference.mean(1)),dim=-1)
        # The benchmark is contemporaneous. A matched reference action has zero shift.
        return center + head(actual) - head(vehicle)

    history, best = [], float('inf')
    saved = out / f'{arm}_{information}_{seed}.pt'
    for step in range(1,steps+1):
        rows = rng.choice(ids['train'],4,replace=False)
        opt.zero_grad(set_to_none=True)
        anchor = predict(rows)
        latent_loss = (anchor-target_z[rows]).square().mean()
        expression_loss = (world.decode(anchor)-target_x[rows]).square().mean()
        loss = latent_loss+.5*expression_loss
        if loss.requires_grad:
            loss.backward()
            opt.step()
        if step == 1 or step % 60 == 0 or step == steps:
            with torch.no_grad():
                val = (world.decode(predict(ids['val']))-target_x[ids['val']]).square().mean(-1).sqrt().mean().item()
            history.append(dict(step=step,latent_mse=latent_loss.item(),expression_mse=expression_loss.item(),val_rmse=val))
            if val < best:
                best, best_step = val, step
                torch.save([module.state_dict() for module in active_modules],saved)
    for module,state in zip(active_modules,torch.load(saved,weights_only=True)):
        module.load_state_dict(state)
    with torch.no_grad():
        test = ids['test']
        anchor = predict(test)
        expr = (world.decode(anchor)-target_x[test]).square().mean(-1).sqrt().tolist()
        latent_rmse = (anchor-target_z[test]).square().mean(-1).sqrt().tolist()
    return dict(arm=arm,information=information,seed=seed,parameters=sum(p.numel() for p in params),
                best_step=best_step,history=history,seconds=perf_counter()-started,checkpoint_sha256=sha(saved),
                rows=[dict(row=int(i),condition=str(archive.data['condition_id'][i]),rmse=e,latent_rmse=l)
                      for i,e,l in zip(test,expr,latent_rmse)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,17,29])
    parser.add_argument('--steps',type=int,default=480)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    data = args.parent/'data/endpoint.npz'
    archive = Archive(data,'endpoint')
    if archive.species != 'abstract' or archive.source_kind != 'contemporaneous_control':
        raise ValueError('This diagnostic only supports the abstract fixture')
    data_hash = sha(data)
    for seed in args.seeds:
        directory = args.parent/f'seed_{seed}'
        initial = directory/'representation.pt'
        endpoint = directory/'endpoint.pt'
        model,payload,stats = load_experiment(endpoint)
        assert payload['archive_hash'] == data_hash and payload['parent_hash'] == sha(initial)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        probe_batch = archive.batch(rng.choice(archive.indices('train'),4,replace=False),stats,'cpu',24,rng)
        gradient = gradient_probe(model,probe_batch)
        parent = read(initial,'cpu')
        fits = [refit(parent,archive,seed,arm,information,args.steps,args.out)
                for arm in ('original','mlp') for information in ('full','no_action','source_free','context_only')]
        receipt = dict(data_sha256=data_hash,parent_sha256=sha(initial),historical_checkpoint_sha256=sha(endpoint),
                       script_sha256=sha(Path(__file__)),torch=str(torch.__version__),device='cpu',precision='fp32',
                       seed=seed,steps=args.steps,batch=4,cap=24,lr=0.001,gradient=gradient,fits=fits)
        (args.out/f'seed_{seed}.json').write_text(json.dumps(receipt,allow_nan=False,indent=2)+'\n')
        print(seed,flush=True)


if __name__ == '__main__':
    main()


