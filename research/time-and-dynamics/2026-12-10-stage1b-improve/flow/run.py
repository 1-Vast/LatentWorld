"""Shared population flows and independent one-shot controls, with grouped validation."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

GENES, PARTICLES = 32, 64
LEVELS = np.array([.1, .3, .5, .7, .9])
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# label, Gaussian base, CFM loss, distribution loss, rollout loss, duration gate, moment head
ROUNDS = [
    ('cell_cfm', False, 1, 0, 0, False, False),
    ('gaussian_cfm', True, 1, 0, 0, False, False),
    ('cell_distribution', False, 0, 1, 0, False, False),
    ('gaussian_distribution', True, 0, 1, 0, False, False),
    ('cell_joint', False, 1, 1, 0, False, False),
    ('gaussian_joint', True, 1, 1, 0, False, False),
    ('cell_roll', False, 1, 1, 1, False, False),
    ('gaussian_roll', True, 1, 1, 1, False, False),
    ('cell_clock_roll', False, 1, 1, 1, True, False),
    ('cell_clock_mean_roll', False, 1, 1, 1, True, True),
]


def tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def quant(x):
    return np.quantile(x, LEVELS, axis=0).T.ravel()


def assignment(x, y):
    return linear_sum_assignment(cdist(x, y, 'sqeuclidean'))[1]


def balance(study, group):
    w = np.zeros(len(group))
    for c in np.unique(study):
        groups = np.unique(group[study == c])
        for g in groups:
            ids = (study == c) & (group == g)
            w[ids] = 1 / (len(groups) * ids.sum())
    return w / w.sum()


class Data:
    def __init__(self, path):
        rng = np.random.default_rng(406)
        with np.load(path) as f:
            self.study, self.group, self.role = [f[k] for k in ('background_id','group_id','split')]
            self.t, self.h = [f[k].astype(float)/24 for k in ('source_time_hours','elapsed_hours')]
            train = self.role == 'train'
            measured = (f['source_observed'][train] & f['target_observed'][train]).all(0)
            self.genes = np.sort(rng.choice(np.flatnonzero(measured), GENES, replace=False))
            rng = np.random.default_rng(3102)
            self.proj = rng.normal(size=(GENES, 24))
            self.proj /= np.linalg.norm(self.proj, axis=0)
            self.cloud, self.q, self.pq = {}, {}, {}
            for side in ('source','target'):
                observations = f[side+'_x'][:,:,self.genes]
                valid, ids = f[side+'_valid'], f[side+'_id']
                clouds, stats, projected = [], [], []
                for x, mask in zip(observations, valid):
                    b = x[mask]
                    ix = np.arange(PARTICLES) % len(b)
                    clouds.append(b[ix])
                    stats.append(quant(b))
                    projected.append(quant(b @ self.proj))
                self.cloud[side], self.q[side], self.pq[side] = tensor(np.stack(clouds)), np.stack(stats), np.stack(projected)
            for role in ('val','test'):
                for k in ('group_id','source_canonical_donor_id'):
                    assert not set(f[k][train]) & set(f[k][self.role == role])
            seq, step = f['trajectory_id'], f['step_index']
            src_id, dst_id = f['source_id'], f['target_id']
            pairs = []
            for name in np.unique(seq):
                ix = np.where(seq == name)[0]
                ix = ix[np.argsort(step[ix])]
                assert (dst_id[ix[:-1]] == src_id[ix[1:]]).all()
                assert len(set(self.role[ix])) == 1
                pairs.extend(zip(ix[:-1], ix[1:]))
            self.pairs = np.array(pairs)
        # All input normalization and the Gaussian base use only train statistics/fixed noise.
        self.scale = self.cloud['source'][train].flatten(0,1).std(0).clamp_min(.25)
        self.x, self.y = (self.cloud[side]/self.scale for side in ('source','target'))
        self.noise = tensor(rng.normal(size=(PARTICLES, GENES)))
        self.noise = (self.noise-self.noise.mean(0))/self.noise.std(0,unbiased=False)
        self.dirs = tensor(self.proj)
        self.quant_index = torch.tensor(np.round(LEVELS*(PARTICLES-1)), dtype=torch.long, device=DEVICE)

    def clock(self, rows, duration=None):
        h = self.h[rows] if duration is None else duration
        return tensor(np.stack([self.t[rows], h], axis=-1))


class Field(nn.Module):
    def __init__(self, gaussian, gated, moments):
        super().__init__()
        self.gaussian, self.gated, self.moments = gaussian, gated, moments
        self.enc = nn.Sequential(nn.Linear(GENES,48),nn.SiLU(),nn.Linear(48,24))
        ctx = 2*GENES + 24 + 2
        self.head = nn.Sequential(nn.Linear(GENES+ctx+1,96),nn.SiLU(),nn.Linear(96,GENES))
        if moments:
            self.mean_head = nn.Sequential(nn.Linear(ctx,48),nn.SiLU(),nn.Linear(48,GENES))

    def context(self, s, clock):
        return torch.cat([s.mean(1), s.std(1,unbiased=False), self.enc(s).mean(1), torch.log1p(clock)],1)

    def initial(self, s, noise):
        if self.gaussian:
            return s.mean(1,keepdim=True) + s.std(1,unbiased=False,keepdim=True)*noise
        return s

    def forward(self, x, u, c, h):
        features = torch.cat([x,c[:,None,:].expand(-1,x.shape[1],-1),u.expand(len(x),x.shape[1],1)],-1)
        velocity = self.head(features)
        if self.moments:
            velocity = velocity - velocity.mean(1,keepdim=True) + self.mean_head(c)[:,None]
        if self.gated:
            velocity = velocity * (-torch.expm1(-h))[:,None,None]
        return velocity

    def advance(self, s, clock, noise):
        x = self.initial(s,noise)
        c = self.context(s,clock)
        for k in range(3):
            u = x.new_full((1,1,1),k/3)
            x = x + self(x,u,c,clock[:,1])/3
        return x


def distribution_loss(p, y, data):
    # Return to common observed expression units for distribution supervision.
    p, y = p*data.scale, y*data.scale
    def discrepancy(a,b):
        return (a.sort(dim=1).values[:,data.quant_index]-b.sort(dim=1).values[:,data.quant_index]).square().mean()
    return discrepancy(p,y) + discrepancy(p@data.dirs,y@data.dirs)


def fit(data, config, direct, updates):
    _, gaussian, wcfm, wdist, wroll, gated, moments = config
    torch.manual_seed(3102)
    model = Field(gaussian,gated,moments).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=.0018)
    rng = np.random.default_rng(992)
    tr = data.role == 'train'
    pair = data.pairs[tr[data.pairs[:,0]]]
    if direct:
        i,j = pair.T
        duration = data.h[i]+data.h[j]
    else:
        i = j = np.flatnonzero(tr)
        duration = data.h[i]
    x,y,clock = data.x[i],data.y[j],data.clock(i,duration)
    start = model.initial(x,data.noise)
    if wcfm:
        pa = np.stack([assignment(a,b) for a,b in zip(start.cpu().numpy(), y.cpu().numpy())])
        aligned = y[torch.arange(len(y),device=DEVICE)[:,None],torch.as_tensor(pa,device=DEVICE)]
    edge_weight = balance(data.study[i],data.group[i])
    path_weight = balance(data.study[pair[:,0]],data.group[pair[:,0]])
    for _ in range(updates):
        ix = rng.choice(len(i),16,p=edge_weight)
        src,dst,segment = x[ix],y[ix],clock[ix]
        loss = src.new_zeros(())
        if wcfm:
            u = torch.rand((len(ix),1,1),device=DEVICE)
            left,right = start[ix],aligned[ix]
            pred = model(torch.lerp(left,right,u),u,model.context(src,segment),segment[:,1])
            loss = loss+(pred-(right-left)).square().mean()
        if wdist:
            loss = loss+distribution_loss(model.advance(src,segment,data.noise),dst,data)
        if wroll:
            a,b = pair[rng.choice(len(pair),16,p=path_weight)].T
            if direct:
                p = model.advance(data.x[a],data.clock(a,data.h[a]+data.h[b]),data.noise)
            else:
                mid = model.advance(data.x[a],data.clock(a),data.noise)
                p = model.advance(mid,data.clock(b),data.noise)
            loss = loss+distribution_loss(p,data.y[b],data)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def scores(data,pred,i,j):
    raw = (pred * data.scale).detach().cpu().numpy()
    q = np.stack([quant(x) for x in raw])
    proj = np.stack([quant(x @ data.proj) for x in raw])
    summary = {}
    for key, err in [('rmse',q-data.q['target'][j]),('projected',proj-data.pq['target'][j])]:
        error = np.sqrt(np.mean(err**2, axis=1))
        by = {g:float(error[data.group[i]==g].mean()) for g in np.unique(data.group[i])}
        summary[key] = float(np.mean(list(by.values())))
        summary[key+'_by_group'] = by
    return summary, q


@torch.no_grad()
def evaluate(data,model,direct,split,cohort,audit=False):
    ix = data.pairs[:,0]
    i,j = data.pairs[(data.role[ix]==split)&(data.study[ix]==cohort)].T
    x = data.x[i]
    if direct:
        forecast = model.advance(x,data.clock(i,data.h[i]+data.h[j]),data.noise)
        score,q = scores(data,forecast,i,j)
        return {'own':score},{'q':q,'i':i,'j':j,'truth':data.q['target'][j],'cloud':(forecast*data.scale).cpu().numpy()}
    mid = model.advance(x,data.clock(i),data.noise)
    forecast = model.advance(mid,data.clock(j),data.noise)
    score,q = scores(data,forecast,i,j)
    result={'own':score}
    arrays={'q':q,'i':i,'j':j,'truth':data.q['target'][j],'cloud':(forecast*data.scale).cpu().numpy(),'mid':(mid*data.scale).cpu().numpy()}
    if audit:
        # Transport displacements between two starts by minimum-cost matching.
        X, M = x.cpu().numpy(),mid.cpu().numpy()
        if model.gaussian:
            M=np.stack([b[assignment(a,b)] for a,b in zip(X,M)])
        delta=M-X
        tr=(data.role=='train')&(data.study==cohort)
        common=[]
        for row in i:
            train=tr&(data.t==data.t[row])&(data.h==data.h[row])
            assert train.any()
            averaged=(data.y[train].mean(1)-data.x[train].mean(1)).mean(0)
            common.append(averaged)
        for name, input_mid in [('common',x+torch.stack(common)[:,None]),('measured',data.x[j])]:
            p=model.advance(input_mid,data.clock(j),data.noise)
            result[name], arrays[name+'_q']=scores(data,p,i,j)
            arrays[name+'_cloud']=(p*data.scale).cpu().numpy()
        swap_scores,swap_clouds,swapi,swapj=[],[],[],[]
        for k,row in enumerate(i):
            other=np.flatnonzero((data.t[i]==data.t[row])&(data.h[i]==data.h[row])&(data.group[i]!=data.group[row]))
            assert len(other)
            mid_np=np.stack([X[k]+delta[l][assignment(X[k],X[l])] for l in other])
            p=model.advance(tensor(mid_np),data.clock(np.full(len(other),j[k])),data.noise)
            swap_scores.append(scores(data,p,np.full(len(other),row),np.full(len(other),j[k]))[0])
            swap_clouds.append((p*data.scale).cpu().numpy())
            swapi.extend([row]*len(other));swapj.extend(i[other])
        arrays.update(swap_cloud=np.concatenate(swap_clouds),swap_row=np.array(swapi),swap_from=np.array(swapj))
        result['swap']={}
        for key in ('rmse','projected'):
            v=np.array([s[key] for s in swap_scores])
            by={g:float(v[data.group[i]==g].mean()) for g in np.unique(data.group[i])}
            result['swap'][key]=float(np.mean(list(by.values())))
            result['swap'][key+'_by_group']=by
    return result,arrays


def main(datafile,out,updates):
    out.mkdir(exist_ok=True,parents=True)
    data=Data(datafile)
    studies=sorted(set(data.study))
    dev={c:{'open':{},'direct':{}} for c in studies}
    start=time.perf_counter()
    for cfg in ROUNDS:
        name=cfg[0]
        for mode in ('open','direct'):
            direct=mode=='direct'
            model=fit(data,cfg,direct,updates)
            torch.save(model.state_dict(),out/f'{name}_{mode}.pt')
            for c in studies:
                res,arr=evaluate(data,model,direct,'val',c)
                dev[c][mode][name]=res['own']
                np.savez_compressed(out/f'dev_{c}_{name}_{mode}.npz',**arr)
        (out/'development.json').write_text(json.dumps(dev,indent=2))
        print(name,round(time.perf_counter()-start,1),flush=True)
    summary={}
    for c in studies:
        summary[c]={}
        for mode in ('open','direct'):
            name=min(dev[c][mode],key=lambda n:dev[c][mode][n]['rmse'])
            cfg=next(q for q in ROUNDS if q[0]==name)
            model=Field(cfg[1],cfg[5],cfg[6]).to(DEVICE)
            model.load_state_dict(torch.load(out/f'{name}_{mode}.pt',map_location=DEVICE))
            for split in ('val','test'):
                res,arr=evaluate(data,model.eval(),mode=='direct',split,c,audit=mode=='open')
                np.savez_compressed(out/f'winner_{c}_{mode}_{split}.npz',**arr,genes=data.genes,levels=LEVELS)
                summary[c][mode+'_'+split]=dict(winner=name,metrics=res,windows=len(arr['i']),groups=len(np.unique(data.group[arr['i']])))
    summary['runtime']={'device':DEVICE,'updates':updates,'seconds':time.perf_counter()-start}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/'axes.npz',genes=data.genes,projection=data.proj,scale=data.scale.cpu().numpy(),noise=data.noise.cpu().numpy())
    print(json.dumps({c:summary[c]['open_test']['winner'] for c in studies}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('edges')
    p.add_argument('output',type=Path)
    p.add_argument('--updates',type=int,default=220)
    args=p.parse_args()
    main(args.edges,args.output,args.updates)
