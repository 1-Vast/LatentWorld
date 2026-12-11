"""BC-LFD: warm-start a shared flow and learn conditional residual velocities in a PCA basis."""
from pathlib import Path
import argparse, copy, hashlib, json, sys, time
import numpy as np
import torch
from torch import nn
ROOT=Path('/root/autodl-tmp')
OLD=ROOT/'lcw_stage1b_twenty_20261210/flow'
sys.path.extend([str(OLD),str(ROOT/'lcw_predictive_equivalence_20261210/flow')])
from run import Data, Field, tensor, balance, LEVELS, assignment
from paired_flow import add_external, windows

BASE={'frequency':(.2,.55,.25),'rank':32,'bound':'none','integrator':('euler',3),'read':'all','shrink':0.,'closure':0.,'match':0.,'shape':0.,'bridge':0.}
FAMILIES=[
('frequency',[(1,0,0),(.5,.5,0),(0,1,0),(.2,.55,.25),(.15,.2,.65)]),
('rank',[4,8,16,24,32]),
('bound',['none','clip_end','damped','tangent','positive_rate']),
('integrator',[('euler',1),('euler',2),('euler',4),('mid',2),('heun',2)]),
('read',['mean','even','alternating','projection','all_projection']),
('shrink',[.003,.02,.1,.4,1.]),
('closure',[.05,.2,.5,-.2,-.5]),
('match',[.015,.05,.15,.4,.8]),
('shape',[.04,.15,.35,-.15,-.35]),
('bridge',[.05,.15,.4,-.15,-.4])]

class Flow(nn.Module):
    def __init__(self,old,U,center):
        super().__init__();self.old=old;self.U=U;self.mu=center
        self.map=nn.Sequential(nn.Linear(32*3+3,64),nn.SiLU(),nn.Linear(64,32))
        nn.init.zeros_(self.map[-1].weight);nn.init.zeros_(self.map[-1].bias)
    def coords(self,x):return (x-self.mu)@self.U
    def decode(self,z):return z@self.U.T+self.mu
    def forward(self,x,clock,cfg):
        z=self.coords(x);mu=z.mean(1,keepdim=True);sd=z.std(1,unbiased=False,keepdim=True)
        c=self.old.context(x,clock);method,n=cfg['integrator'];dt=1/n
        tall=torch.log1p(clock)[:,None,:].expand(-1,z.shape[1],-1)
        def speed(z,s):
            u=z.new_full((len(z),z.shape[1],1),s);xx=self.decode(z)
            base=self.old(xx,u,c,clock[:,1])@self.U
            v=self.map(torch.cat([z,mu.expand_as(z),sd.expand_as(z),tall,u],dim=-1))
            r=cfg['rank']
            if r<32:v=torch.cat([v[:,:,:r],torch.zeros_like(v[:,:,r:])],-1)
            b=cfg['bound']
            if b=='damped':v=torch.tanh(v)
            if b=='tangent':
                vr=(base+v)@self.U.T
                vr=torch.where((xx<=0)&(vr<0),0.,vr)
                return vr@self.U
            if b=='positive_rate':
                vr=(base+v)@self.U.T
                vr=torch.where(vr<0,vr*xx.clamp(min=0,max=1),vr)
                return vr@self.U
            return base+v
        for k in range(n):
            v=speed(z,k*dt)
            if method=='mid':v=speed(z+v*dt/2,(k+.5)*dt)
            if method=='heun':v=(v+speed(z+v*dt,(k+1)*dt))/2
            z=z+dt*v
        raw=self.decode(z)
        return raw.clamp_min(0) if cfg['bound']=='clip_end' else raw

def makepaths(paths,depth):
    return np.asarray([w[k:k+depth] for w in paths for k in range(len(w)-depth+1)],int)

def macro(err,gr):
    by={str(v):float(err[gr==v].mean()) for v in np.unique(gr)}
    return float(np.mean(list(by.values()))),by

def dist(p,y,mode,step,index,direction):
    if mode=='mean':return (p.mean(1)-y.mean(1)).square().mean()
    def q(x):return x.sort(1).values[:,index,:]
    v=q(p)-q(y)
    if mode=='even':v=v[:,:,::2]
    if mode=='alternating':v=v[:,:,step%2::2]
    pp=(q(p@direction)-q(y@direction)).square().mean() if mode in ('projection','all_projection') else 0.
    return pp if mode=='projection' else v.square().mean()+pp

def trajectory(model,data,ids,cfg,arm):
    x=data.x[ids[:,0]]
    if arm=='direct':return model(x,data.clock(ids[:,0],data.h[ids].sum(1)),cfg)
    for rows in ids.T:x=model(x,data.clock(rows),cfg)
    return x

def test(data,net,cfg,arm,paths,role,ext,outputs=None,do_audit=False):
    results={}
    cases=[(s,L) for s in ('Cuomo','Jerber') for L in (2,3)]
    if ext:cases+=[('HUES8_S5',2),('HUES8_S5',3)]
    with torch.no_grad():
        for s,L in cases:
            ix=paths[L];ix=ix[(data.role[ix[:,0]]==role)&(data.study[ix[:,0]]==s)]
            if len(ix)==0:continue
            groups=data.group[ix[:,0]];p=trajectory(net,data,ix,cfg,arm);key=s+'/'+str(L);scores={}
            def score(name, cloud,arrays=None):
                raw=(cloud*data.scale).cpu().numpy();q=np.quantile(raw,LEVELS,axis=1).transpose(1,2,0).reshape(len(raw),160)
                truth=data.q['target'][ix[:,-1]];val,by=macro(np.mean((q-truth)**2,1)**.5,groups)
                scores[name]={'mean':val,'groups':by}
                if outputs is not None:
                    outputs[arm+'/'+key+'/'+name]=raw.astype(np.float32)
                    outputs[key+'/truth']=truth;outputs[key+'/groups']=groups;outputs[key+'/indices']=ix
            score('own',p)
            if do_audit and arm=='open':
                first,second=ix[:,0],ix[:,1];x=data.x[first];mid=net(x,data.clock(first),cfg)
                def forward(st):
                    for rows in ix.T[1:]:st=net(st,data.clock(rows),cfg)
                    return st
                score('observed',forward(data.x[second]));score('hold',x)
                ref=[];sw=[];d=(mid-x).cpu().numpy();xn=x.cpu().numpy()
                for n,i in enumerate(first):
                    origin='Cuomo' if s=='HUES8_S5' else s
                    keep=(data.role=='train')&(data.study==origin)&(data.t==data.t[i])&(data.h==data.h[i])
                    ref.append(x[n]+(data.y[keep].mean(1)-data.x[keep].mean(1)).mean(0))
                    pool=np.flatnonzero((data.t[first]==data.t[i])&(groups!=groups[n]))
                    k=pool[n%len(pool)];sw.append(xn[n]+d[k][assignment(xn[n],xn[k])])
                score('common',forward(torch.stack(ref)));score('swap',forward(tensor(np.stack(sw))))
            results[key]=scores
    return results

def objective(results):
    studies=set(k.split('/')[0] for k in results)
    return float(np.mean([np.mean([v['own']['mean'] for k,v in results.items() if k.startswith(s+'/')]) for s in studies]))

def tune(data,paths,net,cfg,arm,updates):
    rng=np.random.default_rng(5901);torch.manual_seed(5901)
    training={n:ix[data.role[ix[:,0]]=='train'] for n,ix in paths.items()}
    weights={n:balance(data.study[ix[:,0]],data.group[ix[:,0]]) for n,ix in training.items()}
    qindex=torch.as_tensor(np.rint(np.array(LEVELS)*63).astype(int),device=data.x.device)
    opt=torch.optim.AdamW(net.map.parameters(),lr=.0008)
    # The fixed direction bank is only used for training. All external probes are independent.
    for step in range(updates):
        freq=cfg['frequency'];n=int(rng.choice([1,2,3],p=freq));ix=training[n][rng.choice(len(training[n]),12,p=weights[n])]
        first,last=ix[:,0],ix[:,-1];x=data.x[first];clock=data.clock(first,data.h[ix].sum(1))
        if arm=='reconstruct':
            # Same supervised reconstruction task per actual interval, sampled from these paths.
            k=int(rng.integers(n));first=last=ix[:,k];x=data.x[first];clock=data.clock(first)
            z=net(x,clock,cfg)
        elif arm=='direct':z=net(x,clock,cfg)
        else:z=trajectory(net,data,ix,cfg,arm)
        y=data.y[last];u=z*data.scale;target=y*data.scale
        loss=dist(u,target,cfg['read'],step,qindex,data.dirs)
        if cfg['shrink']:
            with torch.no_grad():teacher=net.old.advance(x,clock,data.noise)
            loss=loss+cfg['shrink']*(z-teacher).square().mean()
        if cfg['closure']:
            # Composition as an auxiliary self-supervision, independent of the within-step integrator.
            c1=clock.clone();c1[:,1]*=.5;c2=c1.clone();c2[:,0]+=c1[:,1]
            short=net(net(x,c1,cfg),c2,cfg);long=net(x,clock,cfg)
            if cfg['closure']<0:long=long.detach()
            loss=loss+abs(cfg['closure'])*(short-long).square().mean()
        if cfg['match']:
            # One fixed scalar projection yields monotone paired particle positions at low cost.
            direction=data.dirs[:,step%data.dirs.shape[1]]
            src_order=(x@direction).argsort(1);dst_order=(y@direction).argsort(1)
            idx=src_order[:,:,None].expand_as(x); idy=dst_order[:,:,None].expand_as(y)
            a=x.gather(1,idx);b=y.gather(1,idy);tau=float(rng.uniform());point=a*(1-tau)+b*tau
            # Estimate instantaneous velocity by differentiating the field at a generative tau.
            pred=net.instant(point,x,clock,tau,cfg)
            loss=loss+cfg['match']*(pred-(b-a)).square().mean()
        if cfg['shape']:
            if cfg['shape']>0:extra=(u.std(1)-target.std(1)).square().mean()
            else:
                uu=u-u.mean(1,keepdim=True);vv=target-target.mean(1,keepdim=True);extra=(uu.transpose(1,2)@uu/64-vv.transpose(1,2)@vv/64).square().mean()
            loss=loss+abs(cfg['shape'])*extra
        if cfg['bridge']:
            # A direct arm can generate a single long interval from the same origin for the auxiliary target.
            # Reconstruction compares one measured interval to the frozen observed-conditional response.
            if n>1 and arm!='reconstruct':midreal=data.x[ix[:,-1]];lastclock=data.clock(ix[:,-1])
            else:midreal=x;lastclock=clock
            if cfg['bridge']>0:
                with torch.no_grad():guide=net.old.advance(midreal,lastclock,data.noise)
            else:guide=net(midreal,lastclock,cfg).detach()
            loss=loss+abs(cfg['bridge'])*dist(u,guide*data.scale,'all',step,qindex,data.dirs)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return net.eval()

def instant(self,point,x,clock,tau,cfg):
    z=self.coords(point);s=self.coords(x);u=z.new_full((len(z),z.shape[1],1),tau)
    ctx=self.old.context(x,clock);base=self.old(point,u,ctx,clock[:,1])@self.U
    v=self.map(torch.cat((z,s.mean(1,keepdim=True).expand_as(z),s.std(1,unbiased=False,keepdim=True).expand_as(z),torch.log1p(clock)[:,None,:].expand(-1,z.shape[1],-1),u),-1))
    r=cfg['rank'];v=torch.cat((v[:,:,:r],v.new_zeros((*v.shape[:2],32-r))),-1)
    if cfg['bound']=='damped':v=v.tanh()
    raw=(base+v)@self.U.T
    if cfg['bound']=='tangent':raw=torch.where((point<=0)&(raw<0),0.,raw)
    if cfg['bound']=='positive_rate':raw=torch.where(raw<0,raw*point.clamp(0,1),raw)
    return raw
Flow.instant=instant

def main(args):
    out=args.out;out.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    data=Data(args.data);p0=windows(args.data);native_paths={n:makepaths(p0,n) for n in (1,2,3)}
    pri=Field(False,False,False).to(data.x.device);pri.load_state_dict(torch.load(OLD/'out/cell_roll_open.pt',weights_only=True));pri.eval().requires_grad_(False)
    xt=data.x[data.role=='train'].flatten(0,1);center=xt.mean(0);_,_,V=torch.linalg.svd(xt-center,full_matrices=False)
    U=V.T.contiguous();torch.manual_seed(773)
    init=Flow(pri,U,center).to(data.x.device)
    ident=float((init.decode(init.coords(xt))-xt).abs().max())
    np.savez(out/'axes.npz',U=U.cpu().numpy(),mu=center.cpu().numpy(),genes=data.genes,scale=data.scale.cpu().numpy())
    arms=('open','direct','reconstruct');best={};led=[];dev={}
    for arm in arms:
        b=test(data,init,BASE,arm,native_paths,'val',False)
        best[arm]={'id':0,'value':objective(b),'state':copy.deepcopy(init.map.state_dict()),'cfg':dict(BASE)}
    for block,(field,choices) in enumerate(FAMILIES):
        parent=copy.deepcopy(best)
        for number,choice in enumerate(choices):
            r=5*block+number+1;info={};changes={}
            for arm in arms:
                origin=parent[arm];cfg=dict(origin['cfg']);cfg[field]=choice;net=copy.deepcopy(init);net.map.load_state_dict(origin['state'])
                net=tune(data,native_paths,net,cfg,arm,args.updates)
                scores=test(data,net,cfg,arm,native_paths,'val',False)
                loss=objective(scores);info[arm]={'score':loss,'groups':scores,'parent':origin['id']}
                fname=out/f'{arm}_{r:02d}.pt'
                torch.save({'adapter':net.map.state_dict(),'config':cfg,'parent':origin['id']},fname)
                if loss<best[arm]['value']:
                    best[arm]={'id':r,'value':loss,'state':copy.deepcopy(net.map.state_dict()),'cfg':cfg}
                changes[arm]=cfg
            led.append({'round':r,'change':field+'='+str(choice),'development':{a:info[a]['score'] for a in arms},
                        'parent':{a:info[a]['parent'] for a in arms},'decision':{a:best[a]['id'] for a in arms}})
            dev[str(r)]=info
        print('block',block+1,[(a,best[a]['id'],round(best[a]['value'],5)) for a in arms],round(time.monotonic()-start,1),flush=True)
        (out/'ledger.json').write_text(json.dumps(led,indent=2));(out/'development.json').write_text(json.dumps(dev,indent=2))
    locked={a:{'id':b['id'],'score':b['value'],'cfg':b['cfg']} for a,b in best.items()}
    (out/'lock.json').write_text(json.dumps(locked,indent=2))
    all_paths=p0+add_external(data,args.external);paths={n:makepaths(all_paths,n) for n in (1,2,3)}
    full={};result={}
    for arm in arms:
        w=best[arm];net=copy.deepcopy(init);net.map.load_state_dict(w['state'])
        result[arm]=test(data,net,w['cfg'],arm,paths,'test',True,full,do_audit=True)
    for arm in ('open','direct'):
        frozen={};result['old_'+arm]=test(data,init,BASE,arm,paths,'test',True,frozen)
        full.update({'old_'+k:v for k,v in frozen.items()})
    np.savez_compressed(out/'predictions.npz',**full)
    (out/'summary.json').write_text(json.dumps({'metrics':result,'basis_roundtrip':ident,'seconds':time.monotonic()-start,'steps_per_round_arm':args.updates,'selected':locked},indent=2))
    print('done',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('data');parser.add_argument('external');parser.add_argument('out',type=Path);parser.add_argument('--updates',type=int,default=45)
    main(parser.parse_args())
