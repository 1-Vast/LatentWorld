"""Factorial vehicle-reference supervision on measured concurrent controls."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
DRUG=HERE.parent/'drug'
sys.path.insert(0,str(DRUG))
from run import SEED, STEPS, Transition, actions, digest, macro, mean_by, rmse, tensor, z
import json
import numpy as np
import torch

def outputs(model,x,a,a0,center):
    state=model.state(x)
    active=model.action(torch.cat((x,a),dim=1))
    vehicle=model.action(torch.cat((x,a0),dim=1))
    residual=active-vehicle if center else active
    return x+state+residual,state,residual,state if center else state+vehicle

def fit(x,y,a,a0,ref,inherit,center,supervise):
    torch.manual_seed(SEED)
    model=Transition(64,387)
    if inherit is not None:
        model.state.load_state_dict(inherit)
    opt=torch.optim.Adam(model.parameters(),lr=.004,weight_decay=.0001)
    for _ in range(STEPS):
        opt.zero_grad()
        state=model.state(x)
        active=model.action(torch.cat((x,a),dim=1))
        if center:
            active=active-model.action(torch.cat((x,a0),dim=1))
        error=(x+state+active-y).square().mean()
        if supervise:
            error=error+model.state(ref).square().mean()
        error.backward()
        opt.step()
    return model.eval()

def main():
    panel=np.load(DRUG/'panel.npz');base=np.load(DRUG/'heldout-rna.npz')
    labs,keys=panel['labels'],panel['drug']
    xx,y=z(panel['source']),z(panel['target'])
    x,yy=tensor(xx),tensor(y)
    lookup={k:i for i,k in enumerate(panel['chemicals'])}
    ix=np.array([lookup[k] for k in keys]); fold=ix%5
    hours=labs[:,3].astype(float)
    a=tensor(actions(panel['fp'][ix],labs[:,5].astype(float),hours))
    a0=tensor(actions(np.zeros((len(ix),128)),np.zeros(len(ix)),hours))
    group_names,grp=np.unique(labs[:,:4],axis=0,return_inverse=True)
    assert len(group_names)==52
    for g in np.unique(grp):
        assert np.all(xx[grp==g]==xx[grp==g][0])
    initial=torch.load(DRUG/'stage1.pt',weights_only=True)
    pred={}; state_mag={}; drug_mag={}; null_mag={}
    variants=[('original',False,False),('supervised',False,True),('centered',True,False),('both',True,True)]
    audit=[]
    for k in range(5):
        te,va=fold==k,fold==(k+1)%5
        tr=~(te|va)
        group_sets=[set(grp[m]) for m in (tr,va,te)]
        assert set(keys[tr]).isdisjoint(keys[te])
        trrows=np.flatnonzero(tr)
        gr,ref_idx=np.unique(grp[tr],return_index=True)
        ref_rows=trrows[ref_idx]
        assert np.all(tr[ref_rows])
        audit.append(dict(fold=k,train_groups=len(gr),val_groups=len(group_sets[1]),test_groups=len(group_sets[2]),
                          train_and_test=len(group_sets[0]&group_sets[2]),train_and_val=len(group_sets[0]&group_sets[1]),
                          unique_train_ref_ids=gr.tolist()))
        for name,center,sup in variants:
            for init in ['scratch','transfer']:
                tag=init+'_'+name
                if name=='original':
                    model=Transition(64,387)
                    model.load_state_dict(torch.load(DRUG/f'fold{k}-{init}.pt',weights_only=True))
                else:
                    model=fit(x[tr],yy[tr],a[tr],a0[tr],x[ref_rows],initial if init=='transfer' else None,center,sup)
                with torch.no_grad():
                    out,st,act,null=outputs(model,x[te],a[te],a0[te],center)
                pred.setdefault(tag,np.zeros_like(y))[te]=out.numpy()
                for dest,v in [(state_mag,st),(drug_mag,act),(null_mag,null)]:
                    dest.setdefault(tag,np.zeros(len(y)))[te]=v.square().mean(1).sqrt().numpy()
                if name=='original':
                    np.testing.assert_allclose(out.numpy(),base[init][te],rtol=0,atol=1e-6)
        print('done',k,flush=True)
    scores={}
    for tag,v in pred.items():
        baseline=tag.split('_')[0]+'_original'
        by_key=mean_by(rmse(v,y)-rmse(pred[baseline],y),keys)
        dd=np.array(list(by_key.values()))
        boot=np.random.default_rng(67).choice(dd,(1000,len(dd)),replace=True).mean(1)
        scores[tag]=dict(macro_rmse=macro(v,y,keys),difference=float(dd.mean()),limits=np.quantile(boot,[.025,.975]).tolist(),
                         state_rms=float(np.mean(list(mean_by(state_mag[tag],keys).values()))),
                         active_residual_rms=float(np.mean(list(mean_by(drug_mag[tag],keys).values()))),
                         vehicle_input_change_rms=float(np.mean(list(mean_by(null_mag[tag],keys).values()))))
    disp=macro(xx,y,keys)
    receipt=dict(protocol_sha256=digest(HERE/'PROTOCOL.md'),inputs_sha256={f:digest(DRUG/f) for f in ['stage1.pt','panel.npz','heldout-rna.npz']},
                 folds=audit,drugs=len(set(keys)),wells=len(y),unique_references=len(group_names),rmse_measured_drug_change=disp,
                 strong_ridge_rmse=macro(base['ridge'],y,keys),scores=scores)
    np.savez_compressed(HERE/'heldout.npz',fold=fold,ref=grp,group_names=group_names,**pred,
                        **{'state_'+k:v for k,v in state_mag.items()},**{'residual_'+k:v for k,v in drug_mag.items()},
                        **{'vehicle_'+k:v for k,v in null_mag.items()})
    (HERE/'scores.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
