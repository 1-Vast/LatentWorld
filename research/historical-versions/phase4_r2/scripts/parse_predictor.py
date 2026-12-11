"""Compare a structured location readout against matched Parse mean baselines."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from observation_data import digest
from src.world.config import WorldConfig
from src.world.model import LatentWorld


def score(prediction, truth):
    return (prediction-truth).square().mean(-1).sqrt().tolist()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('clouds','audit','models','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))
    with np.load(args.clouds,allow_pickle=False) as data:
        x = torch.as_tensor(data['x'],device='cuda')
        observed = torch.as_tensor(data['observed'],device='cuda')
        donors = data['donors'].tolist()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    full_mask = observed.expand_as(x)
    src_x, dst_x = x[::2,:,observed].mean(1), x[1::2,:,observed].mean(1)
    for seed in (7,17,29):
        checkpoint = args.models/f'reactome_biological_anchor_{seed}/best.pt'
        world = LatentWorld(WorldConfig.small(x.shape[-1])).cuda()
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        world.load_state_dict(state)
        world.freeze_representation()
        with torch.no_grad():
            z = torch.cat([world.encoder(xs, ms)[0] for xs, ms in zip(x.split(1),full_mask.split(1))])
            oracle_cells = torch.cat([world.decoder(chunk)[:,:,observed].mean(1) for chunk in z[1::2].split(1)])
        src, dst = z[::2], z[1::2]
        src_mean, dst_mean = src.mean(1), dst.mean(1)
        valid = torch.ones(src.shape[:2], dtype=torch.bool,device=x.device)
        results = []
        for fold, split in enumerate(audit['folds']):
            clock = perf_counter()
            train,test = (torch.tensor([donors.index(d) for d in split[key]],device=x.device)
                          for key in ('train_donors','test_donors'))
            assert not set(train.tolist()) & set(test.tolist())
            torch.manual_seed(seed)
            world.load_state_dict(state)
            action = torch.nn.Parameter(torch.randn(1,1,world.config.action_dim,device=x.device)*0.02)
            parameters = list(world.transition.parameters()) + [action]
            opt = torch.optim.AdamW(parameters,lr=3e-4)
            rng = torch.Generator(device=x.device).manual_seed(seed)

            def location(ids, cells):
                signal = action.expand(len(ids),-1,-1)
                return world.transition(src[ids][:,cells],valid[ids][:,cells],signal,torch.zeros_like(signal),spatial_mode='off')['mean']

            curve = []
            for step in range(1,301):
                ids = train[torch.randint(len(train), (4,), device=x.device,generator=rng)]
                cells = torch.randperm(src.shape[1],device=x.device,generator=rng)[:64]
                anchor = location(ids,cells)
                loss_latent = (anchor-dst_mean[ids]).square().mean()
                loss_rna = (world.decoder(anchor)[:,observed]-dst_x[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                (loss_latent+0.5*loss_rna).backward()
                opt.step()
                if step == 1 or step%50 == 0:
                    curve.append(dict(step=step,latent_mse=float(loss_latent.detach()), expression_mse=float(loss_rna.detach())))
            weights = args.out/f'seed_{seed}_fold_{fold}.pt'
            torch.save(dict(transition=world.transition.state_dict(),action=action.detach().cpu()),weights)
            with torch.no_grad():
                anchor = location(test,slice(None))
                simple = src_mean[test]+(dst_mean[train]-src_mean[train]).mean(0)
                predictions = {'structured':world.decoder(anchor)[:,observed],
                    'latent_mean_shift':world.decoder(simple)[:,observed],
                    'rna_mean_shift':src_x[test]+(dst_x[train]-src_x[train]).mean(0),
                    'oracle_decode_mean':world.decoder(dst_mean[test])[:,observed],
                    'oracle_mean_decode':oracle_cells[test]}
                rows = [dict(donor=donors[i],arm=arm,rmse=value) for arm, pred in predictions.items()
                        for i,value in zip(test.tolist(),score(pred,dst_x[test]))]
            results.append(dict(fold=fold,rows=rows,curve=curve,seconds=perf_counter()-clock,
                                parameters=sum(p.numel() for p in parameters),weights_sha256=digest(weights)))
        (args.out/f'seed_{seed}.json').write_text(json.dumps(dict(seed=seed,steps=300,clouds_sha256=digest(args.clouds),
            audit_sha256=digest(args.audit),checkpoint_sha256=digest(checkpoint),script_sha256=digest(Path(__file__)),
            torch=str(torch.__version__),folds=results),allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
