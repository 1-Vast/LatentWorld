"""Replay checkpoints and compute paired, clone-level factorial contrasts."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from run import HERE, ROOT, KINDS, LOSSES, model
from experiment import CONFIG, LatentWorld, prep
from score import clone_interval, interaction_bootstrap, rmse
from verify import read_rna


@torch.no_grad()
def main():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    methods=[(k,o) for k in ('native',*KINDS) for o in LOSSES]
    values={}; pair_matrices={}; max_replay=0.; null_diff=0.; poison=0.; effect={}
    counts={}
    for f in range(5):
        d,xs,mu,sd=prep(f)
        ix=np.flatnonzero(d['fold']==f)
        x,valid=xs[0][0][ix],xs[0][1][ix]
        source={'x':x,'valid':valid,'observed':valid[...,None].expand_as(x)}
        eligible=(d['count'][ix,3:5]>0).all(1)
        d4=(d['count'][ix,1:3]>0).all(1)
        complete=(d['count'][ix]>0).all(1)
        truth=d['target'][ix[eligible],3:5]
        g=truth[:,0]-truth[:,1]
        grad_truth=d['target'][ix[d4],1]-d['target'][ix[d4],2]
        for seed,(kind,obj) in itertools.product((71,103),methods):
            name=f'{kind}-{obj}'
            tag=f'{f}-{seed}-{obj}' if kind=='native' else f'{f}-{seed}-{name}'
            directory=(ROOT if kind=='native' else HERE)/'artifacts'
            a=np.load(directory/(tag+'.npz'))
            w=LatentWorld(CONFIG).cuda() if kind=='native' else model(seed,f,kind)
            w.load_state_dict(torch.load(directory/(tag+'.pt'),weights_only=True));w.eval()
            counts[kind]=sum(p.numel() for p in w.parameters())
            pred=[]
            for j in range(2):
                z=w.initial_state(source)
                act=x.new_zeros((len(ix),1,2));act[:,:,j]=1
                zact=torch.zeros_like(act)
                steps=x.new_full((len(ix),),48.); e=torch.ones_like(steps,dtype=torch.long)
                _,end=w.rollout(z,[act,act],[zact,zact],elapsed_hours=[steps,steps],events=[e,2*e])
                pred.append(read_rna(w,end,mu,sd))
            y=np.stack(pred,1)
            max_replay=max(max_replay,float(abs(y-a['end']).max()))
            assert np.array_equal(ix,a['idx'])
            np.testing.assert_array_equal(a['truth'],d['target'][ix])
            err=(y[eligible,0]-y[eligible,1])-g
            matrix=rmse(err[:,None]-err[None])
            pair_matrices[name,f,seed]=matrix
            q={'branch':rmse(err),'interaction':matrix.sum(1)/(len(matrix)-1),
               'endpoint':rmse(y[eligible]-truth).mean(1),
               'mid_branch':rmse(a['mid'][d4,0]-a['mid'][d4,1]-grad_truth)}
            for k in ('skip_mean','skip_all'):
                yy=a[k][eligible];q[k]=rmse(yy[:,0]-yy[:,1]-g)
            sw=a['swap'][eligible][:,eligible]
            m=rmse(sw[:,:,0]-sw[:,:,1]-g[:,None]);np.fill_diagonal(m,np.nan)
            q['swap']=np.nanmean(m,axis=1)
            cg=d['target'][ix[complete],3]-d['target'][ix[complete],4]
            v=a['restart'][:,0]-a['restart'][:,1]
            q['restart15']=rmse(v-cg)
            q['open15']=rmse(y[complete,0]-y[complete,1]-cg)
            m=rmse(v[None]-cg[:,None]);np.fill_diagonal(m,np.nan)
            q['swap_restart15']=np.nanmean(m,1)
            if kind!='native':
                delta=np.load(directory/(tag+'-disabled.npz'))['end']
                q['disabled_branch']=rmse(delta[eligible,0]-delta[eligible,1]-g)
                change=np.linalg.norm((y[eligible]-delta[eligible]).reshape(sum(eligible),-1),axis=-1)
                effect[name,f,seed]=change
                # The native program action contrast must cancel exactly under matched action/reference.
                dummy_m=torch.tensor(d['target'][ix,0,:16],dtype=torch.float32,device='cuda')[:,None]
                c=torch.cat([x[:,0,:32],x.new_ones((len(ix),2))],dim=1)
                zz=w.transition._program_contrast(w.transition.self_action,dummy_m,c,c)
                null_diff=max(null_diff,float(zz.abs().max()))
                if f==0 and seed==71:
                    qa=np.load(HERE/'poison-checkpoints'/(tag+'.npz'))
                    for k in ('mid','end','skip_all','skip_mean','swap'):
                        poison=max(poison,float(np.max(abs(a[k]-qa[k]))))
            values[name,f,seed]=q
    assert max_replay<1e-4 and null_diff==0 and poison==0
    metrics={}
    for kind,obj in methods:
        name=f'{kind}-{obj}';row={}
        for k in values[name,0,71]:
            v=[np.concatenate([values[name,f,s][k] for f in range(5)]).mean() for s in (71,103)]
            row[k]={'seeds':[float(i) for i in v],'mean':float(np.mean(v))}
        metrics[name]=row
    terms={
        'rank_state_minus_native_state':{'rank3-state':1,'native-state':-1},
        'rank_both_minus_native_both':{'rank3-both':1,'native-both':-1},
        'rank_state_minus_mlp_state':{'rank3-state':1,'mlp4-state':-1},
        'rank_both_minus_mlp_both':{'rank3-both':1,'mlp4-both':-1},
        'native_both_minus_state':{'native-both':1,'native-state':-1},
        'rank_both_minus_state':{'rank3-both':1,'rank3-state':-1},
        'BPSxSSO':{'rank3-both':1,'rank3-state':-1,'native-both':-1,'native-state':1},
        'BPSxRankRelativeToMLP':{'rank3-both':1,'rank3-state':-1,'mlp4-both':-1,'mlp4-state':1},
    }
    comparisons={}
    for label,coef in terms.items():
        row={}
        for k in ('branch','interaction','endpoint'):
            ds=[np.mean([sum(v*values[n,f,s][k] for n,v in coef.items()) for s in (71,103)],axis=0)
                for f in range(5)]
            st=clone_interval(np.concatenate(ds))
            if k=='interaction':
                mats={f:{'d':np.mean([sum(v*pair_matrices[n,f,s] for n,v in coef.items()) for s in (71,103)],axis=0)} for f in range(5)}
                st['ci95']=interaction_bootstrap(mats,'d')
            st['folds']=[float(x.mean()) for x in ds];row[k]=st
        comparisons[label]=row
    baseline=json.loads((ROOT/'scores.json').read_text())['scores']
    res={'metrics':metrics,'paired_contrasts':comparisons,
         'baselines':{k:float(np.mean(list(v.values()))) for k,v in baseline.items() if k in ('ridge/branch','geomed/branch','direct-state/branch','ridge/interaction','geomed/interaction','direct-state/interaction')},
         'parameters':counts,'checked_weights':60,'new_fits':40,'poison_reruns':4,
         'independent_rollout_max':max_replay,'equal_action_reference_max':null_diff,'poison_max':poison,
         'test_output_shift_l2_mean':{name:float(np.mean(np.concatenate([v for (m,f,s),v in effect.items() if m==name]))) for name in ('rank3-state','rank3-both','mlp4-state','mlp4-both')},
         'locked':(HERE/'locked.sha256').read_text().splitlines()}
    (HERE/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False))
    for name,row in metrics.items():
        print(name,*[round(row[k]['mean'],6) for k in ('branch','interaction','endpoint','skip_mean','swap')])
    print('check',max_replay,null_diff,poison)


if __name__=='__main__':
    main()
