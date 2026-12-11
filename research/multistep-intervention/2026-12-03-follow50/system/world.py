"""Source and target normalization is fit only on the caller's training biological systems."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]/'lcw_time_core_ba8d2e46/project'
sys.path.insert(0,str(PROJECT))
from src.world.config import WorldConfig
from src.world.model import LatentWorld

BASE=dict(offset=.45,latent=.25,context=.3,interaction=.12,history=.1,pair=.12,roll=.25,rna=.45,amp=.35,regret=.03,teacher=.08,reliable=.04,clock=.1,shrink=.04,noise=.005)
CANDIDATES=[('offset',1.),('latent',.90),('context',1.),('interaction',.70),('history',.85),('pair',.9),
            ('roll',.85),('rna',1.3),('amp',.83),('regret',.28),('teacher',.62),('reliable',.85),
            ('clock',.95),('shrink',.55),('noise',.095)]
OUTERS=((0,1),(2,3),(4,5))
S=np.load(HERE/'data.npz')
GROUP=json.loads((HERE/'groups.json').read_text())
T=lambda x:torch.as_tensor(x,dtype=torch.float32)
def xy(train,c,arm='full'):
    paired=np.asarray([i for i in train if np.isfinite(S['obs_panel'][i,0,0,0])])
    assert len(paired)
    z=S['z_'+arm];zt=S['zt_'+arm]
    x=np.column_stack((S['source_panel'],z))
    obsrep=np.concatenate((S['obs_panel'],zt),axis=-1)
    y=obsrep.mean(2)
    mean=y[paired,0].mean(0)
    offset=mean-x[paired].mean(0)
    x=x+c['offset']*offset
    sd=np.maximum(np.nanstd(np.r_[y[paired].reshape(-1,96),x[train]],axis=0),np.r_[np.full(64,.3),np.full(32,.05)])
    x=(x-mean)/sd;y=(y-mean)/sd
    tm=np.zeros((len(x),5));tm[:,1]=1;tm[:,2]=21;tm[:,3]=22;tm[:,4]=21+S['longdays']
    fit=y[paired,:,:64].reshape(-1,64);av=fit.mean(0);b=fit-av
    time=tm[paired].ravel()/31.;mt=time.mean()
    coef=b.T@np.linalg.solve(b@b.T+6.*np.eye(len(b)),time-mt)
    clock=lambda q:np.clip((q[...,:64]-av)@coef+mt,-.5,1.5)
    x=np.column_stack((x,clock(x)));y=np.concatenate((y,clock(y)[...,None]),axis=-1)
    weights=1/(1+np.nanmean(np.nanvar(obsrep[paired,:,:,:64],axis=2),axis=(0,1))/.08)
    weights/=weights.mean()
    util=S['utility'];v=util[train].mean(0);s=max(float(util[train].std()),.1)
    return dict(x=T(x),y=T(np.nan_to_num(y)),mask=np.isfinite(y[:,0,0]),sd=T(sd[:64]),mean=T(mean[:64]),
                weights=T(weights),utility=T(util),base=T(v),u_scale=s,days=T(S['longdays']),
                norm=dict(mean=mean,offset=offset,scale=sd,phase_mu=av,phase_coef=coef,phase_center=mt))
class System(nn.Module):
    def __init__(self,n,c):
        super().__init__();self.c=c;self.n=n
        cfg=WorldConfig.small(64,groups=64,latent=97,width=16,heads=2,action_dim=n+4)
        self.native=LatentWorld(cfg)
        self.ctx=nn.Linear(33,16)
        self.basis=nn.Linear(97,8)
        self.drug=nn.Parameter(torch.randn(2,n,8)*.11)
        self.read=nn.Linear(97,1,bias=False)
    def step(self,z,token,h,event):
        c=self.c
        ctx=torch.cat((c['latent']*z[:,64:96],c['clock']*z[:,96:]),-1)
        state=dict(z=z[:,None],valid=torch.ones((len(z),1),dtype=torch.bool),context=c['context']*self.ctx(ctx).tanh())
        return self.native.step(state,token[:,None],torch.zeros_like(token[:,None]),elapsed_hours=h,event=torch.full((len(z),),event,dtype=torch.long),source_kind='pretreatment')['z'][:,0]
    def rstep(self,z,dt,event,index,direct):
        a=torch.zeros(len(z),self.n+4)
        a[:,self.n]=float(index<=2) if not direct else 1.
        if direct:
            a[:,self.n+1]=float(index>=3);a[:,self.n+2]=float(index>=2)
        return self.step(z,a,dt,event)
    def path(self,x,long,direct):
        hrs=[torch.full((len(x),),v) for v in (24.,480.,24.)]+[(long-1).clamp_min(0)*24.]
        state=x;out=[];cumulative=torch.zeros(len(x))
        for j,(ev,dt) in enumerate(zip((1,2,3,0),hrs),1):
            cumulative=cumulative+dt
            state=self.rstep(x if direct else state,cumulative if direct else dt,ev,j,direct)
            out.append(state)
        return torch.stack(out,1)
    def effect(self,state,fmt):
        k=len(state);n=self.n
        z=state[:,None,:].expand(k,n,97).reshape(-1,97)
        token=torch.zeros(k,n,n+4);token[:,:,:n]=torch.eye(n);token[:,:,n+3]=float(fmt)
        # The assay stops at observed control regrowth; endpoint hours per experimental row are unknown.
        effect=self.step(z,token.reshape(-1,n+4),None,1)-self.step(z,torch.zeros(k*n,n+4),None,1)
        linear=self.read(effect).reshape(k,n)
        compressed=torch.cat((state[:,:64],self.c['latent']*state[:,64:96],self.c['clock']*state[:,96:]),dim=-1)
        bilinear=self.basis(compressed).tanh()@self.drug[fmt].T
        return linear+self.c['interaction']*bilinear
    def functional(self,x,mid,ref,base,scale):
        rows=[]
        for f,s in enumerate((x,mid)):
            val=self.effect(torch.cat((s,ref[f][None])),f)
            rows.append(base[f]+scale*self.c['amp']*(val[:-1]-val[-1:]))
        return torch.stack(rows,1)
def centered(a):
    return a-a.mean(-1,keepdim=True)
def trained(train,c,arm,direct,seed,steps=25):
    torch.manual_seed(seed);p=xy(train,c,arm);m=System(p['utility'].shape[-1],c)
    opt=torch.optim.AdamW([*m.native.transition.parameters(),*m.ctx.parameters(),*m.basis.parameters(),m.drug,*m.read.parameters()],lr=.007,weight_decay=.015)
    paired=np.array([i for i in train if p['mask'][i]]);good=np.array([n for n,i in enumerate(train) if p['mask'][i]])
    x=p['x'][train];target=p['utility'][train];scale=p['u_scale'];actual=p['y'][paired];days=p['days'][train]
    for _ in range(steps):
        src=x+c['noise']*torch.randn_like(x)
        path=m.path(src,days,direct)
        zm=src if direct else path[:,1]
        ref=torch.stack((src.mean(0),zm.mean(0)))
        hat=m.functional(src,zm,ref,p['base'],scale)
        # Same source observables are supplied to the direct branch; only rollout consumes its generated middle.
        err=(hat-target)/scale
        lc=err.square().mean()+c['pair']*centered(err).square().mean()+c['history']*centered(err[:,1]-err[:,0]).square().mean()
        cost=(target.amax(-1,keepdim=True)-target)/scale
        lc=lc+c['regret']*(torch.softmax(hat/(.25*scale),-1)*cost).sum(-1).mean()
        wt=(1-c['reliable'])+c['reliable']*p['weights']
        def match(z,y):
            return ((z[...,:64]-y[...,:64]).square()*wt).mean()+.06*(z[...,64:]-y[...,64:]).square().mean()
        lr=match(path[good],actual[:,1:])
        loc=m.rstep(actual[:,1],torch.full((len(good),),480.),2,2,False)
        llocal=match(loc,actual[:,2])
        refobs=[src[good].mean(0),actual[:,2].mean(0)]
        rest=m.functional(src[good],actual[:,2],refobs,p['base'],scale)
        loss=lc+c['rna']*((.25+c['roll'])*lr+(1.-c['roll'])*llocal)+c['teacher']*((rest[:,1]-target[good,1])/scale).square().mean()+c['shrink']*((hat-p['base'])/scale).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),3.);opt.step()
    return m,p
@torch.no_grad()
def evaluate(m,p,train,test,direct,controls):
    x=p['x'];true=p['y']
    path=m.path(x,p['days'],direct)
    mid=x if direct else path[:,1];ref=(x[train].mean(0),mid[train].mean(0))
    def predict(me):return m.functional(x[test],me,ref,p['base'],p['u_scale']).numpy()
    out={'pred':predict(mid[test]),'path':((path[test,:,:64]*p['sd'])+p['mean']).numpy()}
    if controls:
        idx=np.array(test);rotation=np.roll(np.arange(len(test)),1)
        inc=mid-x
        out.update(skip=predict(x[test]+inc[train].mean(0)),swap=predict(x[test]+inc[idx[rotation]]),
                   restart=predict(true[test,2]),unchanged=predict(x[test]))
        out['common']=np.broadcast_to(p['base'].numpy(),out['pred'].shape).copy()
        # RNA exposure-only control. Apply training average stage displacement to the test origin.
        paired=[i for i in train if p['mask'][i]]
        shifts=(true[paired,1:,:64]-true[paired,0:1,:64]).mean(0)
        out['meanpath']=((x[test,None,:64]+shifts)*p['sd']+p['mean']).numpy()
    return out
def measures(test,out,field='pred'):
    y=S['utility'][test];pred=out[field];position={x:k for k,x in enumerate(test)}
    by={}
    for i in test:
        f=position[i];reg=[];hit=[];pairs=[]
        for g in GROUP:
            if g['i']!=i or g['f']!=1:continue
            acts=g['actions'];v=np.array(g['u']);s=pred[f,1,acts]
            pick=np.isclose(s,s.max(),rtol=0,atol=1e-8);reg.append(v.max()-v[pick].mean());hit.append(np.isclose(v[pick],v.max(),rtol=0,atol=1e-9).mean())
            a,b=np.triu_indices(len(v),1);dif=s[a]-s[b];truth=v[a]-v[b];mask=abs(truth)>1e-10
            if mask.any():pairs.append(np.where(abs(dif)<1e-8,.5,dif*truth>0)[mask].mean())
        raw=S['obs_panel'][i,1:].mean(1);rna=None if not np.isfinite(raw).all() else np.sqrt(np.mean((out['path'][f]-raw)**2,1)).tolist()
        contrast=centered_np((pred[f,1]-pred[f,0])-(y[f,1]-y[f,0]))
        by[str(i)]=dict(regret=float(np.mean(reg)),hit=float(np.mean(hit)),pair=float(np.mean(pairs)),contrast=float(np.sqrt(np.mean(contrast**2))),rna=rna)
    return by
def centered_np(x):return x-x.mean(-1,keepdims=True)
def combine(rows):
    rna=[np.mean(d['rna']) for d in rows if d['rna'] is not None]
    return np.mean(rna)+4*np.mean([d['regret'] for d in rows])+.7*np.mean([d['contrast'] for d in rows])
