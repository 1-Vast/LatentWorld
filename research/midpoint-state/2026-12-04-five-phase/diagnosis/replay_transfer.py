"""Rebuild each drug forecast from its training checkpoint and the original arrays."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from src.world.config import WorldConfig
from src.world.model import LatentWorld, decoded_rna_mean


@torch.inference_mode()
def run(root,source):
    data=np.load(source); pred=np.load(root/'transfer-pred.npz'); drug=data['drug']; repeat=data['repeat']
    by=defaultdict(lambda:defaultdict(list)); max_diff=0.; fits=0
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    for seed in (71,103):
        cfg=WorldConfig.small(16,action_dim=2)
        w=LatentWorld(cfg).cuda().eval()
        snap=torch.load(root/f'natural-{seed}.pt',weights_only=True)
        w.load_state_dict(snap['world'])
        for i in np.unique(drug):
            for r in np.unique(repeat):
                train=(drug!=i)&(repeat!=r);test=(drug==i)&(repeat==r)
                dose=np.log(data['dose'])
                ds=torch.tensor((dose[test]-dose[train].mean())/dose[train].std(),device='cuda',dtype=torch.float32)
                token=torch.stack((torch.ones_like(ds),ds),1)[:,None]
                design=token[:,0]
                name=f'{seed}_{i}_{r}'
                np.testing.assert_array_equal(np.flatnonzero(test),pred['ids_'+name])
                for tag in ('frozen','random','reset','finetune','vehicle','dose_only'):
                    if tag in ('vehicle','dose_only'):
                        output=data['source'][test].copy()
                        if tag=='dose_only':
                            design_np=np.column_stack([np.ones(len(drug)),dose])
                            coef=np.linalg.pinv(design_np[train])@(data['target'][train]-data['source'][train])
                            output+=design_np[test]@coef
                    else:
                        ck=torch.load(root/f'{name}-{tag}.pt',weights_only=False)
                        w.transition.load_state_dict(ck['transition'])
                        x=torch.tensor((data['source'][test]-ck['mean'])/ck['scale'],device='cuda',dtype=torch.float32)[:,None]
                        z=w.initial_state(dict(x=x,valid=torch.ones(x.shape[:2],device='cuda',dtype=torch.bool),
                                               observed=torch.ones_like(x,dtype=torch.bool)))
                        step=w.rollout(z,[token],[torch.zeros_like(token)],elapsed_hours=[ds.new_full(ds.shape,24.)],
                                       events=[torch.ones(len(ds),device='cuda',dtype=torch.long)])[0]
                        delta=decoded_rna_mean(w,step)-decoded_rna_mean(w,z)+design@ck['head']
                        output=data['source'][test]+delta.cpu().numpy()*ck['scale']
                        fits+=1
                    max_diff=max(max_diff,float(np.abs(output-pred[tag+'_'+name]).max()))
                    by[tag][str(i)].append(float(np.sqrt(np.mean((output-data['target'][test])**2,axis=1)).mean()))
    assert max_diff<3e-5
    perdrug={k:{i:float(np.mean(v)) for i,v in q.items()} for k,q in by.items()}
    macro={k:float(np.mean(list(v.values()))) for k,v in perdrug.items()}
    return dict(macro=macro,per_drug=perdrug,weights_replayed=fits,maximum_difference=max_diff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('source',type=Path)
    a=p.parse_args();out=run(a.folder,a.source); (a.folder/'transfer-replay.json').write_text(json.dumps(out,indent=2))
    print(out['macro'],out['maximum_difference'])
