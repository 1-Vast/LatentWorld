"""Use only training-clone predictability to shrink the group-specific branch target."""
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiment import CONFIG, LatentWorld, advance, evaluate, prep, tens, to_np
from score import rmse

METHODS=('unit','reliable','uniform','permuted','zero')
SEEDS=(71,103)
PATH=Path('reliability')
BASE=Path('artifacts')


def weights(x,g,ids):
    n=len(ids)
    order=sorted(range(n),key=lambda i:sha256(f"native-reliability/{ids[i]}".encode()).digest())
    fold=np.zeros(n,int);fold[order]=np.arange(n)%4
    q=np.zeros_like(g)
    target=np.zeros_like(g)
    for k in range(4):
        inner=fold!=k
        center=x[inner].mean(0)
        scale=np.maximum(.1,x[inner].std(0))
        X=(x[inner]-center)/scale
        Q=(x[~inner]-center)/scale
        mu=g[inner].mean(0)
        penalty=int(inner.sum())
        dual=np.linalg.solve(X@X.T+penalty*np.eye(penalty),g[inner]-mu)
        q[~inner]=(Q@X.T)@dual
        target[~inner]=g[~inner]-mu
    a=q-q.mean(0); b=target-target.mean(0)
    den=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    corr=np.divide((a*b).sum(0),den,out=np.zeros_like(den),where=den>1.e-12)
    raw=np.clip(corr,0,1)*n/(n+20)
    return raw, np.clip(corr,-1,1)


def targets(d,fold):
    ix=np.flatnonzero(d['fold']!=fold)
    counts=d['count'][ix]
    result={k:[] for k in METHODS}
    audit={}
    for j in (1,3):
        use=(counts[:,j:j+2]>0).all(1)
        ids=ix[use]
        pair=d['target'][ids,j:j+2]; g=pair[:,0]-pair[:,1]
        w,r=weights(d['target'][ids,0], g, d['ids'][ids])
        mu=g.mean(0); c=pair.mean(1)
        rng=np.random.default_rng(8123 if j==1 else 8124)
        wmap={'unit':np.ones_like(w),'reliable':w,'uniform':np.full_like(w,w.mean()),
              'permuted':w[rng.permutation(len(w))],'zero':np.zeros_like(w)}
        audit[str(j)]={'n':int(use.sum()),'mean_weight':float(w.mean()),'positive_genes':int((w>0).sum()),
             'max_weight':float(w.max()),'weight':w.tolist(),'inner_corr':r.tolist()}
        for name,z in wmap.items():
            branch=mu+(g-mu)*z
            adjusted=np.stack((c+branch/2,c-branch/2),1)
            np.testing.assert_allclose(adjusted.mean(1),c,atol=1e-12)
            np.testing.assert_allclose((adjusted[:,0]-adjusted[:,1]).mean(0),mu,atol=1e-12)
            if name=='unit': np.testing.assert_allclose(pair,adjusted,atol=1e-12)
            result[name].append((tens(use),tens(adjusted.astype('float32'))))
    return ix,result,audit


def main():
    PATH.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for fold in range(5):
        d,xs,means,scale=prep(fold)
        ix,labels,winfo=targets(d,fold)
        (PATH/f'{fold}-weights.json').write_text(json.dumps(winfo))
        for seed in SEEDS:
            start=torch.load(BASE/f'init-{fold}-{seed}.pt',weights_only=True)
            assert torch.equal(start['mean'],means) and torch.equal(start['scale'],scale)
            for name in METHODS:
                world=LatentWorld(CONFIG).cuda()
                world.load_state_dict(start['weights'])
                opt=torch.optim.AdamW(itertools.chain(world.encoder.parameters(),world.decoder.parameters(),
                                                      world.transition.parameters()),lr=.001)
                for k in range(100):
                    opt.zero_grad(set_to_none=True)
                    _,m,_,a,b=advance(world,xs[0],ix,means,scale,False)
                    obj=sum((p[mask]-truth).square().mean() for p,(mask,truth) in zip((a,b),labels[name]))/2
                    obj.backward()
                    torch.nn.utils.clip_grad_norm_(world.parameters(),2.)
                    opt.step()
                tag=f'{fold}-{seed}-{name}'
                torch.save(world.state_dict(),PATH/(tag+'.pt'))
                world.eval()
                with torch.no_grad():
                    evaluate(world,d,xs,fold,means,scale,False,PATH/(tag+'.npz'))
                    tr=ix[(d['count'][ix,3:5]>0).all(1)]
                    _,_,_,_,y=advance(world,xs[0],tr,means,scale,False)
                    delta=to_np(y[:,0]-y[:,1]);g=d['target'][tr,3]-d['target'][tr,4]
                    np.savez_compressed(PATH/(tag+'-train.npz'),pred=delta,truth=g)
                print(json.dumps(dict(fold=fold,seed=seed,method=name,loss=float(obj),wD4=winfo['1']['mean_weight'],
                                      wD6=winfo['3']['mean_weight'])),flush=True)


if __name__=='__main__':
    main()
