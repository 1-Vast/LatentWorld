"""Two-step population CFM contrasts on fixed, donor/culture-held-out RNA paths."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

D, N = 8, 32
# name, origin, distribution weight, CFM weight, constrained moments, open-loop loss, steps
ROUNDS = [
 ('gaussian_cfm','noise',0,1,0,0,4), ('state_cfm','state',0,1,0,0,4),
 ('gaussian_swd','noise',1,0,0,0,4), ('state_swd','state',1,0,0,0,4),
 ('gaussian_joint','noise',1,1,0,0,4), ('state_joint','state',1,1,0,0,4),
 ('state_mean','state',1,1,1,0,4), ('state_mean_sd','state',1,1,2,0,4),
 ('state_roll','state',1,1,0,1,4), ('state_mean_roll','state',1,1,1,1,4),
 ('state_mean_sd_roll','state',1,1,2,1,4), ('gaussian_roll','noise',1,1,0,1,4),
 ('direct_cfm','direct',0,1,0,0,4), ('direct_swd','direct',1,0,0,0,4),
 ('direct_joint','direct',1,1,0,0,4), ('direct_mean','direct',1,1,1,0,4),
 ('direct_mean_sd','direct',1,1,2,0,4), ('direct_noise','direct_noise',1,1,0,0,4),
 ('state_mean_sd_roll_euler2','state',1,1,2,1,2),('state_mean_sd_roll_euler8','state',1,1,2,1,8)]


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)


def projection(cohort, data, out):
    keep = np.flatnonzero(data['background_id'] == cohort)
    tr = keep[data['split'][keep]=='train']
    observed = np.flatnonzero(data['source_observed'][tr].all(0) & data['target_observed'][tr].all(0))
    clouds = {}
    for side in ('source','target'):
        for i in tr:
            key = data[side+'_id'][i]
            if key not in clouds:
                clouds[key] = data[side+'_x'][i][data[side+'_valid'][i]][:,observed]
    x = np.concatenate(list(clouds.values()))
    hv = np.argsort(x.var(0))[-128:]
    x = x[:,hv].astype('float64')
    center = x.mean(0)
    val, vec = np.linalg.eigh(np.cov(x.T))
    axes = vec[:,-D:][:,::-1] / np.sqrt(val[-D:][::-1])
    genes = observed[hv]
    np.savez(out/'projection.npz',genes=genes,center=center,axes=axes)
    paths, groups, names, splits, times = [], [], [], [], []
    for name in np.unique(data['trajectory_id'][keep]):
        edges=keep[data['trajectory_id'][keep]==name]
        edges=edges[np.argsort(data['step_index'][edges])]
        if len(edges)<2:
            continue
        # One common two-step window per trajectory limits overlapping outcomes.
        a,b=edges[:2]
        assert data['target_id'][a] == data['source_id'][b]
        bags=[]
        for side,i in [('source',a),('target',a),('target',b)]:
            assert data[side+'_observed'][i,genes].all()
            bag=data[side+'_x'][i][data[side+'_valid'][i]][:,genes]
            # Uniform deterministic subsampling, with replacement only for small bags.
            idx=np.random.default_rng(603+i+(side=='target')*len(data['split'])).choice(len(bag),N,replace=len(bag)<N)
            bags.append((bag[idx]-center)@axes)
        paths.append(bags)
        times.append([data['source_time_hours'][a],data['elapsed_hours'][a],data['elapsed_hours'][b]])
        names.append(str(name)); splits.append(str(data['split'][a]));groups.append(str(data['group_id'][a]))
    return tensor(paths), tensor(times), np.array(names),np.array(splits),np.array(groups)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,24))
        self.velocity=nn.Sequential(nn.Linear(D+24+D*2+4,64),nn.SiLU(),nn.Linear(64,D))
        self.moments=nn.Sequential(nn.Linear(24+D*2+3,32),nn.SiLU(),nn.Linear(32,4))

    def context(self,x,schedule):
        return torch.cat([self.encoder(x).mean(1),x.mean(1),x.std(1,unbiased=False),torch.log1p(schedule/24)],1)

    def forward(self,x,t,context):
        features=torch.cat([x,context[:,None].expand(-1,x.shape[1],-1),t.expand(len(x),x.shape[1],1)],-1)
        return self.velocity(features)


def advance(model,source,schedule,origin,moments,steps,noise):
    context=model.context(source,schedule)
    start = noise.expand_as(source) if 'noise' in origin else source
    x=start
    if moments:
        mean0=start[:,:,:2].mean(1,keepdim=True)
        sd0=start[:,:,:2].std(1,unbiased=False,keepdim=True).clamp_min(1e-5)
        dm,ds=model.moments(context)[:,None].chunk(2,-1)
        mean1=source[:,:,:2].mean(1,keepdim=True)+dm
        sd1=source[:,:,:2].std(1,unbiased=False,keepdim=True)*torch.exp(ds.clamp(-2,2))
    for k in range(steps):
        u=x.new_full((1,1,1),k/steps)
        x=x+model(x,u,context)/steps
        if moments:
            r=(k+1)/steps
            p=x[:,:,:2]-x[:,:,:2].mean(1,keepdim=True)
            if moments==2:
                p=p/p.std(1,unbiased=False,keepdim=True).clamp_min(1e-5)*torch.lerp(sd0,sd1,r)
            x=torch.cat([p+torch.lerp(mean0,mean1,r),x[:,:,2:]],-1)
    return x


def sliced(x,y,dirs):
    return ((x@dirs).sort(1).values-(y@dirs).sort(1).values).square().mean((1,2))


def schedules(t):
    p,h,j=t.unbind(1); zero=p*0
    return (torch.stack([p,h,zero],1),torch.stack([p+h,j,zero],1),torch.stack([p,h,j],1))


def pair(x,y):
    y_np=y.cpu().numpy()
    x_np=x.cpu().numpy()
    paired=[]
    for a,b in zip(x_np,y_np):
        _,p=linear_sum_assignment(cdist(a,b,'sqeuclidean'))
        paired.append(b[p])
    return tensor(paired)


def fit(train,t,groups,config,noise,dirs,updates):
    _,origin,w_dist,w_flow,moments,w_roll,steps=config
    torch.manual_seed(609)
    model=Field().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    a,b,c=schedules(t)
    direct=origin.startswith('direct')
    src=train[:,0] if direct else torch.cat([train[:,0],train[:,1]])
    dst=train[:,2] if direct else torch.cat([train[:,1],train[:,2]])
    clocks=c if direct else torch.cat([a,b]); edge_groups=groups if direct else np.tile(groups,2)
    initial=noise.expand_as(src) if 'noise' in origin else src
    target=pair(initial,dst)
    rng=np.random.default_rng(206)
    def sample(g):
        _,inv,n=np.unique(g,return_inverse=True,return_counts=True)
        p=1/n[inv];return rng.choice(len(g),16,p=p/p.sum())
    for k in range(updates):
        ix=sample(edge_groups); s,e,clock=src[ix],dst[ix],clocks[ix]
        loss=s.new_zeros(())
        if w_flow:
            u=torch.rand((len(s),1,1),device=DEVICE); left,right=initial[ix],target[ix]
            v=model(torch.lerp(left,right,u),u,model.context(s,clock))
            loss=loss+w_flow*(v-(right-left)).square().mean()
        if w_dist:
            forecast=advance(model,s,clock,origin,moments,steps,noise)
            loss=loss+w_dist*sliced(forecast,e,dirs).mean()
        if w_roll:
            ix=sample(groups)
            mid=advance(model,train[ix,0],a[ix],origin,moments,steps,noise)
            end=advance(model,mid,b[ix],origin,moments,steps,noise)
            loss=loss+w_roll*sliced(end,train[ix,2],dirs).mean()
        opt.zero_grad();loss.backward();opt.step()
    return model


def evaluate(model,config,x,t,groups,noise,dirs,train,train_t):
    _,origin,_,_,moments,_,steps=config
    a,b,c=schedules(t)
    if origin.startswith('direct'):
        results={'direct':advance(model,x[:,0],c,origin,moments,steps,noise)}
    else:
        mid=advance(model,x[:,0],a,origin,moments,steps,noise)
        swapped=mid.clone(); valid=np.zeros(len(x),bool)
        skipped=x[:,0].clone()
        # Pool donors only within exact schedules. Swapping clouds measures whole-state reliance.
        for schedule in t.unique(dim=0):
            mask=(t==schedule).all(1); ids=torch.where(mask)[0]
            if len(ids)>1:
                swapped[ids]=mid[ids.roll(1)]; valid[ids.cpu().numpy()]=True
            match=(train_t[:,:2]==schedule[:2]).all(1)
            if match.any():
                delta=(train[match,1].mean(1)-train[match,0].mean(1)).mean(0)
                skipped[ids]+=delta
        results={name:advance(model,m,b,origin,moments,steps,noise) for name,m in
                 [('roll',mid),('swap',swapped),('skip',skipped),('observed',x[:,1])]}
    metrics={}; records={}
    for name,y in results.items():
        sw=sliced(y,x[:,2],dirs).sqrt().cpu().numpy()
        mu=(y.mean(1)-x[:,2].mean(1)).square().mean(1).sqrt().cpu().numpy()
        ok=valid if name=='swap' else np.ones(len(x),bool)
        group={str(g):[float(f[ok & (groups==g)].mean()) for f in (sw,mu)] for g in np.unique(groups[ok])}
        metrics[name]={'groups':group,'n':int(ok.sum()),'mean':np.mean(list(group.values()),axis=0).tolist() if group else None}
        records[name]=y.cpu().numpy()
    return metrics,records


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(602)
    noise=tensor(np.random.default_rng(602).normal(size=(1,N,D)))
    dirs=tensor(np.random.default_rng(603).normal(size=(D,32)));dirs=dirs/dirs.norm(dim=0)
    test_dirs=tensor(np.random.default_rng(604).normal(size=(D,64)));test_dirs=test_dirs/test_dirs.norm(dim=0)
    keys=('source_x','target_x','source_observed','target_observed','source_valid','target_valid','split','source_id','target_id','group_id','trajectory_id','step_index','source_time_hours','elapsed_hours','background_id')
    with np.load(args.data) as f: data={k:f[k] for k in keys}
    for cohort in ('Cuomo','Jerber'):
        dest=Path(args.out)/cohort;dest.mkdir(parents=True,exist_ok=True)
        x,t,names,split,group=projection(cohort,data,dest)
        tr=split=='train';dev=split=='val';test=split=='test'
        assert not(set(group[tr])&set(group[test]))
        val={};start=time.monotonic()
        with torch.no_grad(): np.savez_compressed(dest/'targets.npz',names=names,split=split,groups=group,t=t.cpu().numpy(),clouds=x.cpu().numpy(),eval_dirs=test_dirs.cpu().numpy())
        for i,config in enumerate(ROUNDS,1):
            model=fit(x[tr],t[tr],group[tr],config,noise,dirs,args.updates)
            torch.save(model.state_dict(),dest/f'R{i:02d}.pt')
            with torch.no_grad(): scores,_=evaluate(model,config,x[dev],t[dev],group[dev],noise,test_dirs,x[tr],t[tr])
            val[config[0]]=scores
            print(cohort,i,config[0],list(scores.values())[0]['mean'],flush=True)
        def winner(ids):
            return min(ids,key=lambda j:next(iter(val[ROUNDS[j-1][0]].values()))['mean'][0])
        chosen={'state':winner([2,4,6,7,8,9,10,11,19,20]),'noise':winner([1,3,5,12]),'direct':winner([13,14,15,16,17,18])}
        (dest/'development.json').write_text(json.dumps({'rounds':ROUNDS,'scores':val,'chosen':chosen,'updates':args.updates},indent=2))
        report={}
        # Matched design contrasts are fixed before reading held-out metrics.
        for i in sorted(set(chosen.values())|{1,2,3,4,5,6,7,8,9,10,11,12}):
            config=ROUNDS[i-1];model=Field().to(DEVICE);model.load_state_dict(torch.load(dest/f'R{i:02d}.pt',map_location=DEVICE,weights_only=True));model.eval()
            with torch.no_grad(): scores,clouds=evaluate(model,config,x[test],t[test],group[test],noise,test_dirs,x[tr],t[tr])
            report[config[0]]=scores
            np.savez_compressed(dest/f'R{i:02d}-test.npz',**clouds)
        (dest/'test.json').write_text(json.dumps({'scores':report,'chosen':chosen,'seconds':time.monotonic()-start,'device':str(DEVICE)},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data');parser.add_argument('out');parser.add_argument('--updates',type=int,default=120);parser.add_argument('--device',default='cpu');args=parser.parse_args();DEVICE=torch.device(args.device);main(args)
