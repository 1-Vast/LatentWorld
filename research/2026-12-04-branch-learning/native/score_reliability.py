"""Paired clone-level audit of the predeclared reliability shrinkage contrasts."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch

from reliability import METHODS, PATH, BASE, targets
from experiment import ARMS, CONFIG, LatentWorld, prep
from score import clone_interval, interaction_bootstrap, rmse
from verify import read_rna


@torch.no_grad()
def main():
    data=np.load('cells.npz')
    original_scores=json.loads(Path('scores.json').read_text())
    values={}; pairs={}; align=defaultdict(lambda:np.zeros(5))
    max_replay=0.;input_invariance=0.;baseline_match=0.;weights={}
    for fold in range(5):
        d,xs,mu,sd=prep(fold)
        ix=np.flatnonzero(d['fold']==fold)
        x,valid=xs[0][0][ix],xs[0][1][ix]
        source={'x':x,'observed':valid[...,None].expand_as(x),'valid':valid}
        # Extreme test endpoint replacement must leave all fitted weights and training targets unchanged.
        poison={k:d[k].copy() for k in d.files}
        poison['target'][ix,1:]=np.random.default_rng(427+fold).normal(-100,34,size=poison['target'][ix,1:].shape)
        _,t,a=targets(d,fold);_,u,b=targets(poison,fold)
        assert a==b
        for k in t:
            for (m,y),(z,v) in zip(t[k],u[k]):
                input_invariance=max(input_invariance,float((y-v).abs().max()));assert torch.equal(m,z)
        weights[fold]={k:{v:o[v] for v in ('n','positive_genes','mean_weight','max_weight')} for k,o in a.items()}
        state=LatentWorld(CONFIG).cuda().eval()
        for seed in (71,103):
            eligible=(d['count'][ix,3:]>0).all(1)
            complete=(d['count'][ix]>0).all(1)
            for name in METHODS:
                tag=f'{fold}-{seed}-{name}'
                a=np.load(PATH/(tag+'.npz'))
                state.load_state_dict(torch.load(PATH/(tag+'.pt'),weights_only=True))
                arm=[]
                for j in range(2):
                    z=state.initial_state(source)
                    act=x.new_zeros((len(ix),1,2)); act[:,:,j]=1
                    zz=torch.zeros_like(act); delta=x.new_full((len(ix),),48.); e=torch.ones_like(delta,dtype=torch.long)
                    _,last=state.rollout(z,[act,act],[zz,zz],elapsed_hours=[delta,delta],events=[e,2*e])
                    arm.append(read_rna(state,last,mu,sd))
                y=np.stack(arm,1)
                max_replay=max(max_replay,float(abs(y-a['end']).max()))
                if name=='unit':
                    raw=np.load(BASE/f'{fold}-{seed}-state.npz')
                    baseline_match=max(baseline_match,float(abs(a['end']-raw['end']).max()))
                truth=d['target'][ix[eligible],3]-d['target'][ix[eligible],4]
                q=a['end'][eligible,0]-a['end'][eligible,1]
                metrics={}
                err=q-truth
                metrics['branch']=rmse(err)
                delta=rmse(err[:,None]-err[None])
                pairs[fold,seed,name]=delta
                metrics['interaction']=delta.sum(1)/(len(delta)-1)
                metrics['endpoint']=rmse(a['end'][eligible]-d['target'][ix[eligible],3:5]).mean(1)
                for k in ('skip_mean','skip_all'):
                    y=a[k][eligible];metrics[k]=rmse(y[:,0]-y[:,1]-truth)
                swap=a['swap'][eligible][:,eligible]
                e=rmse(swap[:,:,0]-swap[:,:,1]-truth[:,None])
                np.fill_diagonal(e,np.nan)
                metrics['swap']=np.nanmean(e,1)
                gt=d['target'][ix[complete],3]-d['target'][ix[complete],4]
                m=a['restart'][:,0]-a['restart'][:,1]
                metrics['restart15']=rmse(m-gt)
                metrics['open15']=rmse(a['end'][complete,0]-a['end'][complete,1]-gt)
                e=rmse(m[None]-gt[:,None]); np.fill_diagonal(e,np.nan)
                metrics['swap_restart15']=np.nanmean(e,1)
                values[fold,seed,name]=metrics
                tr=np.load(PATH/(tag+'-train.npz'))
                for part,p,y in [('train',tr['pred'],tr['truth']),('test',q,truth)]:
                    er=p-y;pp=p-p.mean(0);yy=y-y.mean(0)
                    align[name,part]+=np.array([len(p),rmse(er).sum(),np.square(pp).sum(),np.square(yy).sum(),(pp*yy).sum()])
    assert max_replay<1e-4 and input_invariance==0
    # The unit control recomputes arm means in float64, then casts to float32 for the GPU.
    out={};aggr={};comp={}
    for name in METHODS:
        diag={}
        for k in values[0,71,name]:
            label=[float(np.concatenate([values[f,s,name][k] for f in range(5)]).mean()) for s in (71,103)]
            diag[k]={'seed71':label[0],'seed103':label[1],'mean':float(np.mean(label))}
        out[name]=diag
        aggr[name]={}
        for part in ('train','test'):
            n,r,x,y,xy=align[name,part]
            aggr[name][part]={'rmse':r/n,'magnitude':np.sqrt(x/y),'cosine':xy/np.sqrt(x*y)}
    for name in ('unit','uniform','permuted','zero'):
        comp[name]={}
        for k in ('branch','interaction','endpoint'):
            ds=[np.mean([values[f,s,'reliable'][k]-values[f,s,name][k] for s in (71,103)],axis=0) for f in range(5)]
            res=clone_interval(np.concatenate(ds));res['folds']=[float(x.mean()) for x in ds]
            if k=='interaction':
                mat={f:{'d':np.mean([pairs[f,s,'reliable']-pairs[f,s,name] for s in (71,103)],axis=0)} for f in range(5)}
                res['ci95']=interaction_bootstrap(mat,'d')
            comp[name][k]=res
    uniform_share={k:(out['unit'][k]['mean']-out['uniform'][k]['mean'])/(out['unit'][k]['mean']-out['reliable'][k]['mean'])
                   for k in ('branch','interaction')}
    obj={'metrics':out,'relative_to_reliable_minus_control':comp,'same_weight_fraction_of_gain':uniform_share,
         'alignment':aggr,'weights':weights,'full_archives_replayed':50,'replay_max_abs':max_replay,'poisoned_training_target_max_abs':input_invariance,
         'unit_endpoint_predictions_vs_main_max_abs':baseline_match,'protocol_sha':Path('reliability-protocol.sha256').read_text().split()[0]}
    Path('reliability-results.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
    print({k:(v['branch']['mean'],v['interaction']['mean']) for k,v in out.items()},flush=True)


if __name__=='__main__':
    main()
