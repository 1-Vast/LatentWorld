"""Single drug response on an entire held-out cell line, after native pretraining."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from native import restore, dump


def build_fold(panel, test, ck):
    train, control = panel.fold(test)
    input_col, model_col = panel.overlap(ck["genes"])
    assert len(input_col) and len(np.unique(input_col)) == len(input_col)
    train_lines = sorted(set(panel.cell[train]))
    assert test not in train_lines and set(panel.action[control]) == {"control"}
    rep = panel.obs["replicate"].astype(str)
    y = panel.expression
    rng = np.random.default_rng(165)
    groups, observations = [], []
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()

    def make_group(key, rows):
        chosen = rng.choice(rows, min(96, len(rows)), replace=False)
        raw = y[chosen][:, input_col]
        xs = np.zeros((len(chosen),len(mu)), np.float32)
        xs[:, model_col] = np.clip((raw-mu[model_col])/sd[model_col], -8, 8)
        groups.append((key, xs))
        return y[rows].mean(0, dtype=np.float64)

    for line in train_lines:
        for r in sorted(set(rep[train][panel.cell[train]==line])):
            sel = train[(panel.cell[train]==line) & (rep[train]==r)]
            baseline = sel[panel.action[sel]=="control"]
            if not len(baseline):
                continue
            source = make_group((line,r),baseline)
            for j,a in enumerate(panel.drugs):
                ids = sel[panel.action[sel]==a]
                if len(ids):
                    observations.append((len(groups)-1,j,y[ids].mean(0,dtype=np.float64)-source))
    source = make_group((test,"deployment"), control)
    gi = np.array([o[0] for o in observations])
    ai = np.array([o[1] for o in observations])
    delta = np.stack([o[2] for o in observations])
    lines = np.array([groups[k][0][0] for k in gi])
    common = np.stack([np.mean([delta[(ai==j)&(lines==l)].mean(0) for l in train_lines
                                if np.any((ai==j)&(lines==l))],0) for j in range(len(panel.drugs))])
    if not np.isfinite(common).all():
        raise ValueError("incomplete training drug menu")
    residual = delta-common[ai]
    _,_,vt = np.linalg.svd(residual,full_matrices=False)
    basis = vt[:min(8,len(vt))]
    scale = np.maximum((residual@basis.T).std(0),.03)
    mask = np.zeros(len(mu),bool)
    mask[model_col] = True
    return groups,mask,gi,ai,common,source,basis,scale,(residual@basis.T)/scale,train_lines


def fit(panel, held, path, name, out, steps):
    torch.manual_seed(730)
    m,_,ck = restore(path)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.transition.parameters():
        p.requires_grad_(True)
    m.eval()
    groups,mask,gi,ai,common,source,basis,scale,target,lines = build_fold(panel,held,ck)
    use = torch.from_numpy(mask).cuda()
    with torch.no_grad():
        raw = []
        for _,rows in groups:
            x = torch.from_numpy(rows).cuda()[None]
            raw.append(m.normalize(m.encoder(x,use.view(1,1,-1).expand_as(x))[0])[0])
    width,latent = max(map(len,raw)),m.config.latent
    z = torch.zeros(len(raw),width,latent,device="cuda")
    valid = torch.zeros(len(raw),width,dtype=torch.bool,device="cuda")
    for i,v in enumerate(raw):
        z[i,:len(v)] = v
        valid[i,:len(v)] = True

    def encode(g, actions):
        a = torch.nn.functional.one_hot(actions,num_classes=m.config.action_dim).float().unsqueeze(1)
        null = torch.zeros_like(a)
        s = dict(z=z[g],valid=valid[g],context=z.new_zeros(len(g),m.config.width))
        kw = dict(elapsed_hours=z.new_full((len(g),),24.),
                  event=torch.ones(len(g),dtype=torch.long,device="cuda"),
                  source_kind="contemporaneous_control")
        return m.state_mean(m.step(s,a,null,**kw))-m.state_mean(m.step(s,null,null,**kw))

    g = torch.as_tensor(gi,device="cuda")
    a = torch.as_tensor(ai,device="cuda")
    y = torch.as_tensor(target,dtype=torch.float32,device="cuda")
    read = nn.Linear(latent,y.shape[1],bias=False).cuda()
    params = [*m.transition.parameters(),*read.parameters()]
    opt = torch.optim.AdamW(params,lr=.001,weight_decay=.02)
    history = []
    for step in range(steps):
        raw_prediction = read(encode(g,a))
        means = torch.stack([raw_prediction[a==j].mean(0) for j in range(len(panel.drugs))])
        prediction = raw_prediction-means[a]
        loss = (prediction-y).square().mean()+.2*prediction.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if step%20==0:
            history.append(float(loss.detach()))
    with torch.inference_mode():
        train_pred = read(encode(g,a))
        center = torch.stack([train_pred[a==j].mean(0) for j in range(len(panel.drugs))])
        at = torch.arange(len(panel.drugs),device="cuda")
        forecast = read(encode(torch.full_like(at,len(groups)-1),at))
        extra = ((forecast-center).cpu().numpy()*scale)@basis
    torch.save(dict(transition=m.transition.state_dict(),read=read.state_dict(),basis=torch.tensor(basis),
                    scale=torch.tensor(scale),common=torch.tensor(common),center=center.cpu(),
                    fit_steps=steps),out/(name+"-"+held+".pt"))
    info = dict(held=held,training_lines=lines,n_origin_genes=int(mask.sum()),
                training_replicate_drugs=len(ai),fit_groups=[k for k,_ in groups[:-1]],
                test_controls=len(panel.fold(held)[1]),loss_history=history,rank=len(basis))
    return source+common+extra,source+common,info


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=140)
    args=parser.parse_args()
    sys.path.insert(0,str(args.benchmark))
    from paper_panel import PaperPanel
    panel=PaperPanel()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    metadata={}
    for name in ("paired-natural","rna-natural","initial-natural","paired"):
        rows,base=[],[]
        for held in panel.lines:
            result,mu,info=fit(panel,held,args.run/(name+".pt"),name,args.out,args.steps)
            rows.extend(result)
            base.extend(mu)
            metadata[name+"_"+held]=info
        np.savez_compressed(args.out/(name+".npz"),labels=panel.labels,pred=np.array(rows))
        if name=="paired-natural":
            np.savez_compressed(args.out/"common.npz",labels=panel.labels,pred=np.array(base))
        dump(args.out/"fit.json",metadata)
        print(name,flush=True)
