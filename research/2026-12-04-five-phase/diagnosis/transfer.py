"""Cross-domain initialization/freeze ablation on matched natural and perturbation RNA."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from src.world.config import WorldConfig
from src.world.model import LatentWorld,decoded_rna_mean


def tensor(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)


def state(w,x):
    x=x[:,None,:]
    return w.initial_state({'x':x,'observed':torch.ones_like(x,dtype=torch.bool),
                            'valid':torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)})


def advance(w,s,action,event):
    ref=torch.zeros_like(action)
    return w.step(s,action,ref,elapsed_hours=action.new_full((len(action),),24.),
                  event=torch.full((len(action),),event,device=action.device,dtype=torch.long))


def fit_natural(history,seed):
    torch.manual_seed(seed)
    config=WorldConfig.small(16,action_dim=2)
    w=LatentWorld(config).cuda()
    original=copy.deepcopy(w.transition.state_dict())
    x0=history[:,:-1].reshape(-1,16)
    scale=np.maximum(x0.std(0),.05); center=x0.mean(0)
    x=tensor((x0-center)/scale); y=tensor((history[:,1:].reshape(-1,16)-center)/scale)
    action=x.new_zeros((len(x),1,2)); opt=torch.optim.AdamW(w.parameters(),lr=.001,weight_decay=0)
    for _ in range(80):
        s=state(w,x); f=decoded_rna_mean(w,advance(w,s,action,0))
        loss=(f-y).square().mean()+(decoded_rna_mean(w,s)-x).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(w.parameters(),2.);opt.step()
    changed={k:float((v-original[k]).abs().max()) for k,v in w.transition.state_dict().items() if v.is_floating_point()}
    w.eval()
    return w,original,changed


def adapt(w,init,tag,d,tr,te):
    model=copy.deepcopy(w)
    if tag.startswith('random') or tag.startswith('reset'):
        model.transition.load_state_dict(init)
    learn=tag in ('finetune','reset')
    model.requires_grad_(False)
    model.transition.requires_grad_(learn)
    x,y,dose=d['source'],d['target'],np.log(d['dose'])
    center=x[tr].mean(0); scale=np.maximum(x[tr].std(0),.05)
    X=tensor((x-center)/scale); delta=tensor((y-x)/scale)
    dose=tensor((dose-dose[tr].mean())/max(dose[tr].std(),1.e-6))
    a=torch.stack((torch.ones_like(dose),dose),dim=1)[:,None,:]
    design=torch.stack([torch.ones_like(dose),dose],dim=1)
    z=state(model,X)
    prior=decoded_rna_mean(model,z).detach()
    def displace(ix):
        ss={k:v[ix] for k,v in z.items()}
        return decoded_rna_mean(model,advance(model,ss,a[ix],1))-prior[ix]
    with torch.no_grad():
        start=displace(tr)
        beta=torch.linalg.lstsq(design[tr],delta[tr]-start).solution.detach()
    beta.requires_grad_(True)
    opt=torch.optim.AdamW([beta]+list(model.transition.parameters()) if learn else [beta],lr=.001,weight_decay=0)
    for _ in range(30):
        pred=displace(tr)+design[tr]@beta
        loss=(pred-delta[tr]).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([beta]+list(model.transition.parameters()),2.);opt.step()
    with torch.no_grad():
        pred=(displace(te)+design[te]@beta).cpu().numpy()*scale+x[te]
    return pred,dict(transition=model.transition.state_dict(),head=beta.detach(),mean=center,scale=scale)


def main(input_path,out):
    d=np.load(input_path);out.mkdir(exist_ok=True); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    check={}; diffs={}; arrays={}
    drug,repeat=d['drug'],d['repeat']
    for seed in (71,103):
        base,original,changed=fit_natural(d['cuomo'],seed)
        diffs[str(seed)]=changed
        torch.save({'world':base.state_dict(),'random_transition':original},out/f'natural-{seed}.pt')
        tagstats={}
        for i in np.unique(drug):
            for r in np.unique(repeat):
                tr=np.flatnonzero((drug!=i)&(repeat!=r)); te=np.flatnonzero((drug==i)&(repeat==r))
                dose=np.column_stack((np.ones(len(drug)), np.log(d['dose'])))
                simple=d['source'][te]+dose[te]@np.linalg.lstsq(dose[tr],(d['target']-d['source'])[tr],rcond=None)[0]
                name=f'{seed}_{i}_{r}'
                arrays['ids_'+name]=te; pred={'dose_only':simple,'vehicle':d['source'][te]}
                for tag in ('frozen','random','reset','finetune'):
                    p,weights=adapt(base,original,tag,d,tr,te)
                    pred[tag]=p
                    torch.save(weights,out/f'{name}-{tag}.pt')
                for tag,p in pred.items():
                    arrays[tag+'_'+name]=p
                    tagstats.setdefault(tag,[]).append(float(np.sqrt(np.mean((p-d['target'][te])**2,axis=1)).mean()))
        check[str(seed)]={key:float(np.mean(v)) for key,v in tagstats.items()}
    np.savez_compressed(out/'transfer-pred.npz',**arrays)
    result=dict(scores=check,natural_parameter_change=diffs,sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),training_histories=len(d['cuomo']),
                drug_wells=len(drug),drugs=len(np.unique(drug)),replicates=len(np.unique(repeat)))
    (out/'transfer.json').write_text(json.dumps(result,indent=2))
    print(check,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.input,a.out)
