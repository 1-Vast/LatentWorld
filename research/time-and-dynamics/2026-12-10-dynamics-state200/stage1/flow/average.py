"""Fit an interval-average physical velocity, and span-matched direct ridge controls."""
from pathlib import Path
import argparse,copy,json,sys
import numpy as np
import torch
from torch import nn
from study import *
from run import quant

class Average(nn.Module):
    def __init__(self,base,U,center,maxh):
        super().__init__();self.base=base;self.U=U;self.center=center;self.maxh=maxh
        self.adjust=nn.Sequential(nn.Linear(99,64),nn.SiLU(),nn.Linear(64,32))
        nn.init.zeros_(self.adjust[-1].weight);nn.init.zeros_(self.adjust[-1].bias)
    def advance(self,x,clock):
        h=clock[:,1,None,None]/self.maxh;z=(x-self.center)@self.U;cc=torch.log1p(clock)[:,None,:].expand(-1,x.shape[1],-1)
        ctx=torch.cat((z,z.mean(1,keepdim=True).expand_as(z),z.std(1,unbiased=False,keepdim=True).expand_as(z),cc,h.expand(len(x),x.shape[1],1)),2)
        # Base log-expression displacement used as the constant velocity for a unit normalized duration.
        mean=self.base.advance(x,clock,None)-x
        return x+h*(mean+self.adjust(ctx)@self.U.T)

def main(datafile,external,out):
    data=Data(datafile);orig=windows(datafile);paths={n:makepaths(orig,n) for n in (1,2,3)}
    tr={n:v[data.role[v[:,0]]=='train'] for n,v in paths.items()}
    dscale=float(np.median(data.h[data.role=='train']))
    summary={};preds={}
    ax=np.load(out/'axes.npz');U=tensor(ax['U']);mu=tensor(ax['mu'])
    old=Field(False,False,False).to(data.x.device);old.load_state_dict(torch.load(OLD/'out/cell_roll_open.pt',weights_only=True));old.eval().requires_grad_(False)
    # Fit protocol/length-conditioned aggregate RNA readouts for real three-step paths.
    ridge={}
    def stats_fit(ri,alpha):
        i,j=ri[:,0],ri[:,-1];x=data.q['source'][i];y=data.q['target'][j];w=balance(data.study[i],data.group[i]);mc=w@x;sc=np.maximum(np.sqrt(w@((x-mc)**2)),.15)
        def feat(ix):
            a=ix[:,0]
            return np.c_[np.ones(len(a)),np.log1p(data.t[a]),np.log1p(data.h[ix].sum(1)),(data.q['source'][a]-mc)/sc/np.sqrt(x.shape[1])]
        X=feat(ri);C=np.linalg.solve((X.T*w)@X+alpha*np.eye(X.shape[1]),(X.T*w)@(y-x))
        return feat,C,mc,sc
    for n in (2,3):
        ix=paths[n];train=ix[data.role[ix[:,0]]=='train'];val=ix[data.role[ix[:,0]]=='val']
        opts=[]
        for al in (.0003,.003,.03,.3):
            feat,C,mc,sc=stats_fit(train,al);pred=data.q['source'][val[:,0]]+feat(val)@C
            pred=np.sort(pred.reshape(len(val),32,5),axis=-1).reshape(len(val),160)
            es=np.mean((pred-data.q['target'][val[:,-1]])**2,1)**.5
            value=np.mean([macro(es[data.study[val[:,0]]==s],data.group[val[:,0]][data.study[val[:,0]]==s])[0] for s in np.unique(data.study[val[:,0]])])
            opts.append((value,al,feat,C,mc,sc))
        _,al,f,C,mc,sc=min(opts,key=lambda v:v[0]);ridge[n]=(f,C);preds.update({f'ridge_mean_{n}':mc,f'ridge_scale_{n}':sc,f'ridge_coef_{n}':C})
    candidates={}
    for strength in (0.,.2):
        torch.manual_seed(128);net=Average(old,U,mu,dscale).to(data.x.device);opt=torch.optim.AdamW(net.adjust.parameters(),lr=.0015)
        rng=np.random.default_rng(171)
        for step in range(240):
            n=int(rng.choice((1,2,3),p=(.4,.4,.2)));rows=tr[n];i=rows[:,0];w=balance(data.study[i],data.group[i]);batch=rows[rng.choice(len(i),16,p=w)]
            z=data.x[batch[:,0]];clock=data.clock(batch[:,0],data.h[batch].sum(1));origin=z
            for ix in batch.T:z=net.advance(z,data.clock(ix))
            q=dist(z*data.scale,data.y[batch[:,-1]]*data.scale,'all',step,data.quant_index,data.dirs)
            if n>1 and strength:
                long=net.advance(origin,clock)
                q=q+strength*((long-z)*data.scale).square().mean()
            opt.zero_grad();q.backward();opt.step()
        key='avg'+str(strength);torch.save(net.state_dict(),out/(key+'.pt'));candidates[key]=net.eval()
    allpaths=orig+add_external(data,external);allw={n:makepaths(allpaths,n) for n in (2,3)}
    with torch.no_grad():
        for sp in ('val','test'):
            for s in ('Cuomo','Jerber','HUES8_S5'):
                for n,rows in allw.items():
                    r=rows[(data.role[rows[:,0]]==sp)&(data.study[rows[:,0]]==s)]
                    if not len(r):continue
                    first,last=r[:,0],r[:,-1];grp=data.group[first];gt=data.q['target'][last]
                    f,C=ridge[n];pred=data.q['source'][first]+f(r)@C;vals={'ridge':np.sort(pred.reshape(len(r),32,5),axis=2).reshape(len(r),160)}
                    stat={}
                    for key,net in candidates.items():
                        origin=data.x[first];z=origin
                        for ix in r.T:z=net.advance(z,data.clock(ix))
                        long=net.advance(origin,data.clock(first,data.h[r].sum(1)))
                        a,b=(np.stack([quant(p) for p in (k*data.scale).cpu().numpy()]) for k in (z,long))
                        vals[key]=a;stat[key+'/composition_error']=macro(np.mean((a-b)**2,1)**.5,grp)[0]
                        clock=data.clock(first,np.zeros(len(first)))
                        stat[key+'/zero_horizon']=float((net.advance(origin,clock)-origin).abs().max())
                    for mode,v in vals.items():
                        stats,by=macro(np.mean((v-gt)**2,1)**.5,grp);stat[mode]=stats;preds[sp+s+str(n)+mode]=v
                    summary[sp+'/'+s+'/'+str(n)]=stat
    np.savez_compressed(out/'average_predictions.npz',**preds)
    (out/'average.json').write_text(json.dumps(summary,indent=2));print({k:v for k,v in summary.items() if k.startswith('test')})
if __name__=='__main__':main(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
