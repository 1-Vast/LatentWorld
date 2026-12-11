"""Independently reproduce forecasts and inspect what remains outside a rank-two state."""
import json, sys
from pathlib import Path
import numpy as np
from equiv import archive
out=Path(sys.argv[1]);summary=json.loads((out/'summary.json').read_text());receipt={}
for name,ids,stages,x,rep,meta in archive.panels():
    old=np.load(out/(name+'_full.npz'));rows=old['rows'];y=rep.mean(-1);held=old['held'];data={}
    def score(p,aa):
        target=y[rows][...,aa];pred=p[...,aa];e=pred-target
        a,b=np.triu_indices(len(aa),1)
        de=e[:,0]-e[:,1]
        return {'between':float(np.sqrt(((de[...,a]-de[...,b])**2).mean(-1)).mean()),
                'pair':float(np.sqrt(((e[...,a]-e[...,b])**2).mean(-1)).mean()),
                'regret':float(np.mean(target.max(-1)-np.take_along_axis(target,pred.argmax(-1)[...,None],-1)[...,0]))}
    saved={};largest=0.
    for m in ('rna','functional','shuffled','teacher'):
        if m=='teacher' and name=='A673':continue
        probe=[];ref=[];common=[];dist=[];ort=[]
        for f,te in enumerate(rows):
            w=np.load(out/f'{name}_{f}_{m}_validated.npz')
            tr=w['train'];B=w['axis'];scale=w['zscale'];X=(x[:,:,w['genes']]-w['xmean'])/w['xscale'];z=X@B/scale
            zopen=z[te,0];re=[]
            for _ in range(y.shape[1]):
                zopen=zopen@w['T'];re.append(zopen)
            pred=np.stack(re,1)@w['W']+w['ym']
            largest=max(largest,float(abs(pred-old[m+'/validated/open'][f]).max()))
            measured=w['ym']+z[:,1:]@w['W']
            np.testing.assert_allclose(measured[te],old[m+'/validated/measured'][f],atol=1e-12)
            v=X[:,1:]-(X[:,1:]@B)@B.T;Z=v[tr].reshape(-1,64)
            target=(y-measured)[tr].reshape(len(Z),-1)
            add=(Z.T@np.linalg.solve(Z@Z.T+np.eye(len(Z))*64,target))
            probe.append(measured[te]+v[te]@add);ref.append(measured[te])
            common.append(w['ym']+np.zeros_like(probe[-1]))
            fake=np.load(out/f'{name}_{f}_shuffled_fixed.npz')['axis']
            real=np.load(out/f'{name}_{f}_functional_fixed.npz')['axis']
            dist.append(float(np.linalg.norm(fake@fake.T-real@real.T,'fro')))
            ort.append(np.linalg.norm(B.T@B-np.eye(2)))
        data[m]=dict(full_before=score(np.array(ref),np.arange(y.shape[-1])),full_after_residual_probe=score(np.array(probe),np.arange(y.shape[-1])),
           held_before=score(np.array(ref),held),held_after_residual_probe=score(np.array(probe),held),basis_max_orthogonality_error=float(max(ort)))
        saved[m+'_resid_pred']=probe
    for k,v in summary[name]['results'].items():
        for tag,selection in [('full',np.arange(y.shape[-1])),('held_actions',held)]:
            s=score(old[k],selection)
            for key,k2 in [('pair','pair_rmse'),('between','between_rmse'),('regret','regret')]:
                largest=max(largest,abs(s[key]-v[tag][k2]))
    receipt[name]=dict(metrics=data,fold_shuffled_projector_frobenius_range=[min(dist),max(dist)],max_recomputed_error=largest,n_window_scores=6*len(summary[name]['results']))
    np.savez_compressed(out/f'{name}_residual_probe.npz',**saved)
(out/'verification.json').write_text(json.dumps(receipt,indent=2))
print({n:(r['max_recomputed_error'],r['fold_shuffled_projector_frobenius_range'],r['metrics']['functional']) for n,r in receipt.items()})
