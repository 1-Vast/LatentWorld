import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def fit(x, train, validation, out, name, seed, device, steps):
    torch.manual_seed(seed)
    selection = np.random.default_rng(seed)
    full = x[train]
    center, scale = full.mean(0), full.std(0).clip(min=.05)
    train_data = torch.from_numpy((full-center)/scale).to(device)
    del full
    valid_data = torch.from_numpy((x[validation]-center)/scale).to(device)
    mask_rng = torch.Generator(device=device).manual_seed(seed+11)
    valid_mask = torch.rand(valid_data.shape, device=device, generator=mask_rng)<.25
    model = nn.Sequential(nn.Linear(256,64), nn.Tanh(), nn.Linear(64,12), nn.Linear(12,256)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    history=[]
    batches = iter(())
    for step in range(1,steps+1):
        idx = next(batches, None)
        if idx is None:
            permutation=selection.permutation(len(train))
            batches=iter(permutation[i:i+512] for i in range(0,len(train),512))
            idx=next(batches)
        values=train_data[idx]
        mask=torch.rand(values.shape,device=device,generator=mask_rng)<.25
        prediction=model(values.masked_fill(mask,0))
        loss=(prediction[mask]-values[mask]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,steps) or step%500==0:
            with torch.no_grad():
                pred=model(valid_data.masked_fill(valid_mask,0))
                score=float((pred[valid_mask]-valid_data[valid_mask]).square().mean())
            history.append(dict(arm=name,seed=seed,step=step,train_mse=float(loss.detach()),validation_mse=score))
    arrays=dict(center=center,scale=scale)
    for i, layer in enumerate((model[0],model[2]),1):
        arrays[f'w{i}']=layer.weight.detach().cpu().numpy().T
        arrays[f'b{i}']=layer.bias.detach().cpu().numpy()
    np.savez(out/f'{name}_{seed}.npz',**arrays)
    print(name,seed,len(train),history[-1],flush=True)
    return history


def main(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    a=np.load(args.atlas/'expression.npy',mmap_mode='r')
    ar=np.load(args.atlas/'groups.npz')['split']
    c=np.load(args.cuomo)
    cm=json.loads(args.cuomo.with_suffix('.json').read_text())
    am=json.loads((args.atlas/'atlas.json').read_text())
    assert cm['genes']==am['features']
    cr=np.array([r['split'] for r in cm['populations']])[c['population']]
    cx=c['x']*np.float32(np.log(2.))
    at=np.flatnonzero(ar==0)
    ct=np.flatnonzero(cr=='train')
    cv=np.flatnonzero(cr=='validation')
    av=np.random.default_rng(42).choice(np.flatnonzero(ar==1),8192,replace=False)
    args.out.mkdir(exist_ok=False)
    rows=[]
    for seed in (7,17,29):
        subset=np.random.default_rng(seed).choice(at,len(ct),replace=False)
        np.save(args.out/f'atlas_matched_rows_{seed}.npy',subset)
        for name,x,tr,va in [('atlas_full',a,at,av),('atlas_matched',a,subset,av),('cuomo',cx,ct,cv)]:
            rows+=fit(x,tr,va,args.out,name,seed,args.device,args.steps)
    with (args.out/'learning_curves.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (args.out/'training.json').write_text(json.dumps({'steps':args.steps,'batch':512,'seed':[7,17,29],
        'atlas_train':len(at),'cuomo_train':len(ct),'atlas_validation_sample':len(av),
        'device':torch.cuda.get_device_name() if args.device=='cuda' else 'cpu','torch':str(torch.__version__)},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Compute-matched atlas and Cuomo pretraining')
    for k in ('atlas','cuomo','out'): parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2200)
    parser.add_argument('--device',default='cuda')
    main(parser.parse_args())
