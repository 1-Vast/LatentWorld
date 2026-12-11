"""Compare residual generators on an existing single-condition donor benchmark."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from observation_data import digest
from src.world.config import WorldConfig
from src.world.model import LatentWorld


def fit_fold(world, x, z, observed, train, test, seed, steps, out):
    rng = torch.Generator(device=z.device).manual_seed(seed)
    train, test = (torch.as_tensor(index, device=z.device) for index in (train, test))
    source, target = z[::2], z[1::2]
    initial = source.mean(1)
    true_center = target.mean(1)
    target_mean = x[1::2].mean(1)[:, observed]
    shift = (true_center[train] - initial[train]).mean(0)
    anchor = initial + shift
    # Train residual shape separately. The decoder and donor anchors stay fixed.
    residual = target - true_center[:, None]
    pool = residual[train].flatten(0, 1)
    covariance = torch.cov(pool.T)
    chol = torch.linalg.cholesky(covariance + 1e-5 * torch.eye(z.shape[-1], device=z.device))
    project = nn.Linear(z.shape[-1], world.config.width).to(z.device)
    flow = world.flow
    trainable = list(flow.parameters()) + list(project.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=3e-4)
    curve = []
    for step in range(1, steps + 1):
        donors = train[torch.randint(len(train), (4,), generator=rng, device=z.device)]
        take = torch.randint(target.shape[1], (4, 64), generator=rng, device=z.device)
        real = residual[donors[:, None], take]
        noise = torch.randn(real.shape, generator=rng, device=z.device)
        t = torch.rand((*real.shape[:2], 1), generator=rng, device=z.device)
        estimate = flow(torch.lerp(noise, real, t), t, project(initial[donors])[:, None])
        loss = (estimate - (real - noise)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            curve.append({'step': step, 'train_mse': float(loss.detach())})
    flow.eval()
    torch.save({'flow': flow.state_dict(), 'project': project.state_dict()}, out)
    distances = []
    with torch.no_grad():
        # Score in a common raw log-expression panel without post-decoder shifts.
        for repeat in (71, 72, 73):
            evaluation_rng = torch.Generator(device=z.device).manual_seed(repeat)
            take = torch.randperm(target.shape[1], generator=evaluation_rng, device=z.device)[:128]
            truth = x[1::2][test][:, take][:, :, observed]
            noise = torch.randn((len(test), 128, z.shape[-1]), generator=evaluation_rng, device=z.device)
            empirical = pool[torch.randint(len(pool), (len(test), 128), generator=evaluation_rng, device=z.device)]
            generated = flow.sample(project(initial[test])[:, None], 128, 8, noise)
            truth_self = torch.cdist(truth, truth).mean((1,2))
            variants = {'anchor': torch.zeros_like(noise), 'gaussian': noise @ chol.T,
                        'empirical': empirical, 'flow': generated}
            for name, delta in variants.items():
                y = world.decoder(anchor[test, None] + delta - delta.mean(1, keepdim=True))[:, :, observed]
                energy = (2*torch.cdist(y, truth).mean((1,2)) - torch.cdist(y,y).mean((1,2)) - truth_self) / observed.sum().sqrt()
                rmse = (y.mean(1)-target_mean[test]).square().mean(1).sqrt()
                var_rmse = (y.var(1,unbiased=False)-truth.var(1,unbiased=False)).square().mean(1).sqrt()
                distances.extend(dict(donor_index=i,repeat=repeat,arm=name,energy=e,rmse=r,variance_rmse=v)
                                 for i,e,r,v in zip(test.tolist(),energy.tolist(),rmse.tolist(),var_rmse.tolist()))
    return {'curve':curve,'rows':distances,'parameters':sum(p.numel() for p in trainable),'checkpoint_sha256':digest(out)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('clouds','audit','models','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--steps',type=int,default=300)
    cli.add_argument('--seeds',type=int,nargs='+',default=[7,17,29])
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))
    with np.load(args.clouds,allow_pickle=False) as data:
        x = torch.as_tensor(data['x'],device='cuda')
        observed = torch.as_tensor(data['observed'],device='cuda')
        donors = data['donors'].tolist()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for seed in args.seeds:
        checkpoint = args.models/f'reactome_biological_anchor_{seed}/best.pt'
        world = LatentWorld(WorldConfig.small(x.shape[-1])).cuda()
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        world.load_state_dict(state)
        world.freeze_representation()
        with torch.no_grad():
            z = torch.cat([world.encoder(chunk,observed.expand_as(chunk))[0] for chunk in x.split(1)],dim=0)
        records = []
        for fold, split in enumerate(audit['folds']):
            start = perf_counter()
            train, test = ([donors.index(d) for d in split[k]] for k in ('train_donors','test_donors'))
            assert not set(train) & set(test)
            torch.manual_seed(seed)
            world.load_state_dict(state)
            world.flow.train()
            torch.cuda.reset_peak_memory_stats()
            result = fit_fold(world,x,z,observed,train,test,seed,args.steps,args.out/f'seed_{seed}_fold_{fold}.pt')
            records.append(dict(fold=fold,train_donors=split['train_donors'],test_donors=split['test_donors'],
                                seconds=perf_counter()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),**result))
        (args.out/f'seed_{seed}.json').write_text(json.dumps(dict(seed=seed,steps=args.steps,genes=int(observed.sum()),
            torch=str(torch.__version__),anchor='source latent mean plus training donor mean shift',
            measured_space='log1p(CP10k)',clouds_sha256=digest(args.clouds),audit_sha256=digest(args.audit),
            frozen_checkpoint_sha256=digest(checkpoint),script_sha256=digest(Path(__file__)),donor_order=donors,folds=records),
            allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
