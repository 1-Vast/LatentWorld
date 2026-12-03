import json
import numpy as np
import torch
from world import S,HERE,OUTERS,GROUP,trained

def ft(m,z):
    c=m.c
    return m.basis(torch.cat([z[:,:64],c['latent']*z[:,64:96],c['clock']*z[:,96:]],1)).tanh()
@torch.no_grad()
def check(m,p,train,test):
    x=p['x'];mid=m.path(x,p['days'],False)[:,1]
    ref=[x[train].mean(0),mid[train].mean(0)];pa=[i for i in train if p['mask'][i]]
    real=p['y'][pa,2];ro=[x[pa].mean(0),real.mean(0)]
    def differences(a,b):return (ft(m,a)-ft(m,b[None])).numpy().astype(float)
    D=np.concatenate([differences(mid[train],ref[1]),differences(real,ro[1])])
    u,s,v=np.linalg.svd(D,full_matrices=True);rank=int((s>1e-7*s[0]).sum());null=v[rank:]
    scale=p['u_scale']*m.c['amp']*m.c['interaction'];H=differences(mid[test],ref[1])
    def f(ids,me,r):return m.functional(x[ids],me,r,p['base'],p['u_scale']).numpy()
    old=f(test,mid[test],ref);src=f(train,mid[train],ref);obs=f(pa,real,ro)
    bypass=abs(f(test[::-1],mid[test],ref)[:,1]-old[:,1]).max().item()
    norm0=float(torch.linalg.vector_norm(m.drug[1]));opts=[]
    for j,i in enumerate(test):
        for gr in GROUP:
            if i!=gr['i'] or gr['f']!=1:continue
            acts=np.asarray(gr['actions']);a,b=acts[np.argsort(-old[j,1,acts])[:2]]
            gap=float(old[j,1,a]-old[j,1,b]);proj=null.T@(null@H[j])
            if np.linalg.norm(proj)<1e-7 or gap<=1e-7:continue
            sh=(gap+max(1e-4,.05*gap))/(2*scale*(proj@proj))*proj
            opts.append((np.linalg.norm(sh)*np.sqrt(2)/norm0,j,int(a),int(b),sh))
    out=dict(rank=rank,dimension=D.shape[1],clean_queries=len(D),bypass=bypass,singular=s.tolist())
    if not opts:return out
    ratio,j,a,b,sh=min(opts,key=lambda a:a[0]);m.drug[1,a]-=torch.from_numpy(sh).float();m.drug[1,b]+=torch.from_numpy(sh).float()
    after=f(test,mid[test],ref)
    err=float(max(abs(f(train,mid[train],ref)-src).max(),abs(f(pa,real,ro)-obs).max()))
    margin=float(after[j,1,b]-after[j,1,a])
    assert margin>0 and err<5.e-6 and bypass<1e-6
    out.update(relative_readout_change=float(ratio),train_max=err,old_margin=float(old[j,1,a]-old[j,1,b]),new_margin=margin,held_line=str(S['lines'][test[j]]))
    return out
def main():
    torch.set_num_threads(1);rows=[]
    for j,pair in enumerate(OUTERS):
        t=list(pair);fr=[i for i in range(6) if i not in t];d=HERE/f'{j}-open'
        conf=json.loads((d/'lock.json').read_text())['config']
        m,p=trained(fr,conf,'full',False,37)
        with torch.no_grad():
            mid=m.path(p['x'],p['days'],False)[:,1];ref=(p['x'][fr].mean(0),mid[fr].mean(0))
            before=m.functional(p['x'][t],mid[t],ref,p['base'],p['u_scale']).numpy()
        assert np.allclose(before,np.load(d/'full-37.npz')['pred'],atol=2e-6)
        rows.append(check(m,p,fr,t))
    (HERE/'identifiability.json').write_text(json.dumps(rows,indent=2));print(rows)
if __name__=='__main__':main()
