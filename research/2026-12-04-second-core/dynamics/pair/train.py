"""Early RNA supervision with fixed or state-dependent same-lineage dependence."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist


torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
PANELS=Path('/root/autodl-tmp/lcw_origin_information50_20261203/panels')
METHODS=('marginal fixed','pair fixed','pair conditional','direct joint','ordinary mixture','common')
TIMES=(10,30,70)
SHRINK=(.02,.15)


def outcomes(n):
    count=n.sum(1)
    marginal=n/count[:,None]
    pair=n[:,:,None]*n[:,None,:]
    j=np.arange(n.shape[1]);pair[:,j,j]-=n
    return marginal,pair/(count*(count-1))[:,None,None]


def reference(y,part):
    if not np.any(part):part=np.ones(len(y),bool)
    p=y[part]/y[part].sum(1,keepdims=True)
    b=p.mean(0)+1e-5/p.shape[1];b/=b.sum()
    v=np.vstack((.75*p+.25*b,b))
    w=np.r_[np.full(len(p),.8/len(p)),.2+1e-5];w/=w.sum()
    return (v.T*w)@v


def bases(y):
    p,u=outcomes(y);freq=np.einsum('nii->n',u)
    all=np.ones(len(y),bool)
    bounds=np.quantile(freq,[.33,.67]); partition=np.searchsorted(bounds,freq)
    # Always include the same reference as the public postprocessing module.
    a=reference(y,all)
    vs=[.45*a+.55*reference(y,partition==j) for j in range(3)]
    return torch.as_tensor(a),torch.as_tensor(np.stack(vs))


def balance(p,k):
    with torch.no_grad():
        s=torch.ones_like(p)
        for _ in range(55):
            cur=s*torch.einsum('nij,nj->ni',k,s)
            s=s*(p/torch.clamp(cur,min=1e-25)).sqrt()
        j=s[:,:,None]*s[:,None,:]*k
        assert (j.sum(2)-p).abs().max()<3e-6
    return j


def pcs(x,tr):
    x=np.asarray(x,dtype=np.float64)
    mu=x[tr].mean(0)
    sd=np.maximum(x[tr].std(0),.20)
    z=np.clip((x-mu)/sd,-5.,5.)
    _,_,v=np.linalg.svd(z[tr],full_matrices=False)
    out=z@v[:24].T
    return torch.as_tensor(out/np.maximum(out[tr].std(0),.3))


class Net(nn.Module):
    def __init__(self,width,ncat,method):
        super().__init__()
        self.input=nn.Linear(width,12)
        self.step=nn.Linear(12,12,bias=False)
        self.margin=nn.Linear(12,ncat)
        self.dep=nn.Linear(12,3)
        if method=='direct joint':
            self.pair=nn.Linear(12,ncat*(ncat+1)//2)

    def forward(self,x):
        h=self.input(x).tanh()
        return h+.4*self.step(h).tanh()


def distribution(net,x,method,a,b):
    z=net(x)
    p=.999*net.margin(z).softmax(1)+.001/a.shape[0]
    if method=='direct joint':
        ix=torch.triu_indices(len(a),len(a))
        val=net.pair(z)
        logk=torch.log(a+1e-9).expand(len(z),-1,-1).clone()
        logk[:,ix[0],ix[1]]+=val
        logk[:,ix[1],ix[0]]=logk[:,ix[0],ix[1]]
        joint=logk.flatten(1).softmax(1).reshape(len(z),len(a),len(a))
        return joint.sum(2),joint,None
    if method=='ordinary mixture':
        # Convex mixture of training-derived joint tables without marginal calibration.
        joint=torch.einsum('ns,sij->nij',net.dep(z).softmax(1),b)
        return joint.sum(2),joint,None
    if method=='pair conditional':
        k=torch.einsum('ns,sij->nij',net.dep(z).softmax(1),b)
    else:
        k=a.expand(len(z),-1,-1)
    return p,balance(p,k),k


def nll(t,p):
    return -(t*torch.log(p.clamp(min=1e-20))).flatten(1).sum(1)


def path(model,x,y,tr,te,method,lam,times,seed=71):
    if method=='common':
        a,_=bases(y[tr])
        return {n:(a.sum(1).expand(len(te),-1).numpy(),a.expand(len(te),-1,-1).numpy()) for n in times}
    a,b=bases(y[tr])
    rr,uu=map(torch.as_tensor,outcomes(y[tr]))
    torch.manual_seed(seed)
    net=Net(x.shape[1],len(a),method)
    with torch.no_grad():
        net.margin.bias.copy_(torch.log(a.sum(1)+1e-8))
    opt=torch.optim.AdamW(net.parameters(),lr=.018,weight_decay=0.)
    forecasts={}
    for i in range(1,max(times)+1):
        opt.zero_grad(); p,j,k=distribution(net,x[tr],method,a,b)
        loss=nll(rr,p).mean()
        if method in ('pair conditional','pair fixed'):
            # Implicit differentiation of diagonal balancing: (diag(p)+J) d(log s)=dp.
            with torch.no_grad():
                v=torch.linalg.solve(torch.diag_embed(p)+j,rr.unsqueeze(-1)).squeeze(-1)
                grad_k=j*(v[:,:,None]+v[:,None,:])-uu
            loss+=.5*((-2*v*p).sum(1)+(grad_k*torch.log(k.clamp(min=1e-25))).sum((1,2))).mean()
        elif method in ('direct joint','ordinary mixture'):
            loss+=.5*nll(uu,j).mean()
        loss+=lam*sum(v.square().mean() for name,v in net.named_parameters() if name.endswith('weight'))
        loss.backward();opt.step()
        if i in times:
            with torch.no_grad():
                p,j,_=distribution(net,x[te],method,a,b)
                forecasts[i]=(p.numpy(),j.numpy())
    return forecasts


def score(y,p,j):
    r,u=outcomes(y)
    return np.stack([-(r*np.log(np.maximum(p,1e-20))).sum(1),
                     -(u*np.log(np.maximum(j,1e-20))).sum((1,2))],axis=1)


def ridge(x,y,tr,te,lam):
    tx=x[tr].numpy();vx=x[te].numpy()
    r,u=outcomes(y[tr]);vec=np.concatenate((r,u.reshape(len(tr),-1)),1)
    w=np.exp(-cdist(vx,tx,'sqeuclidean')/(x.shape[1]*lam))
    v=(w@vec+.05*vec.mean(0))/(w.sum(1)[:,None]+.05)
    k=r.shape[1]; p=v[:,:k];j=v[:,k:].reshape(len(te),k,k)
    a,_=bases(y[tr]);j=.99*j+.01*a.numpy()
    return j.sum(2),j


def choose_and_freeze(name,x,y,g,tr,te):
    choices={}; archive={}
    perm=np.array(sorted(tr,key=lambda i:hashlib.sha256(('nested-'+str(g[i])).encode()).hexdigest()))
    val=perm[::5]; fit=np.setdiff1d(tr,val)
    vx=pcs(x,fit); fullx=pcs(x,tr)
    permtest=np.random.default_rng(913).permutation(te)
    vscore={}
    for method in METHODS+('direct kernel joint',):
        candidates=[]
        for lam in SHRINK if method!='direct kernel joint' else (.25,1.,4.,16.):
            preds={0:ridge(vx,y,fit,val,lam)} if method=='direct kernel joint' else path(None,vx,y,fit,val,method,lam,TIMES)
            for epochs,(p,j) in preds.items():
                loss=score(y[val],p,j).mean(0)
                candidates.append((float(loss[0]+.5*loss[1]),float(lam),epochs))
        best,lam,epochs=min(candidates)
        choices[method]=[lam,epochs]
        xx=fullx.clone()
        aug=np.r_[te,permtest]
        if method=='direct kernel joint':p,j=ridge(xx,y,tr,aug,lam)
        else:p,j=path(None,xx,y,tr,aug,method,lam,[epochs])[epochs]
        for when,order in [('own',slice(0,len(te))),('wrong',slice(len(te),None))]:
            archive[f'{method}/{when}/p']=p[order].copy()
            archive[f'{method}/{when}/j']=j[order].copy()
        vscore[method]=best
    # Break the association between an ancestor's RNA and its whole later family.
    method='pair conditional'
    lam,epochs=choices[method]
    xx=fullx.clone()
    xx[tr]=fullx[np.random.default_rng(742).permutation(tr)]
    p,j=path(None,xx,y,tr,te,method,lam,[epochs])[epochs]
    archive['shuffled training ancestry/own/p']=p
    archive['shuffled training ancestry/own/j']=j
    archive['test']=te;archive['train']=tr
    np.savez_compressed(name+'-forecast.npz',**archive)
    Path(name+'-lock.json').write_text(json.dumps({'params':choices,'internal_validation':vscore},indent=2))


def execute(stage):
    if stage=='historical':
        for panel in ('G-csf','CellTag'):
            a=np.load(PANELS/(panel+'.npz'))
            x,y,g,role=[a[k] for k in ('x','y','group','split')]
            if panel=='CellTag':y=a['rep'].sum(1)
            else:y=np.rint(y*a['future_n'][:,None])
            ok=y.sum(1)>=2
            x,y,g,role=[v[ok] for v in (x,y,g,role)]
            if np.max(y.sum(1))<=1.001:continue
            tr=np.flatnonzero(role!='test');te=np.flatnonzero(role=='test')
            if len(te) and len(tr)>8:choose_and_freeze(panel,x,y.astype(float),g,tr,te)
    else:
        a=np.load('umbilical.npz');x,y,g=a['x'],a['y'].astype(float),a['groups']
        for c in ('DMSO','UM171'):
            for e in ('A','B'):
                te=np.flatnonzero((a['condition']==c)&(a['experiment']==e))
                tr=np.flatnonzero((a['condition']==c)&(a['experiment']!=e))
                assert len(set(g[tr])&set(g[te]))==0
                choose_and_freeze(c+'-'+e,x,y,g,tr,te)


def grade():
    a=np.load('umbilical.npz');y=a['y'].astype(float)
    out={}
    for f in sorted(Path('.').glob('*-forecast.npz')):
        if f.name.startswith(('CellTag','G-csf')):continue
        arr=np.load(f);t=arr['test'];name=f.name.split('-forecast')[0]
        scores={}
        for key in arr.files:
            if key.endswith('/p'):
                prefix=key[:-2]
                s=score(y[t],arr[key],arr[prefix+'/j'])
                scores[prefix]=s.mean(0).tolist()
        out[name]={'clones':len(t),'scores':scores}
    Path('scores.json').write_text(json.dumps(out,indent=2))
    for name,rr in out.items():print(name,{k:[round(vv,5) for vv in v] for k,v in rr['scores'].items() if '/own' in k},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='score':grade()
    else:execute(sys.argv[1])
