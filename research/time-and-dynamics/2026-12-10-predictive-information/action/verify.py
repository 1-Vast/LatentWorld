"""Independent raw assay re-score, crossfit perturbation and entire lineage exchange."""
from pathlib import Path
import sys,json
from itertools import permutations
import numpy as np
import arms
out=Path(sys.argv[1]); res={}
for name,ids,tags,x,rep,meta in arms.archive.panels():
    w=np.load(out/f'{name}_predictions.npz');rows=w['rows'];truth=rep.mean(-1)[rows]
    summary=json.loads((out/'summary.json').read_text())[name]; y=rep.mean(-1)
    errors=[];tech={};same={};counts=0
    for label in w.files:
        if not label.startswith(('primary/','fixed/')):continue
        pr=w[label];err=(truth-pr);err-=err.mean(-1,keepdims=True)
        choice=pr.argmax(-1);gr=truth.max(-1)-np.take_along_axis(truth,choice[...,None],-1)[...,0]
        for s in range(y.shape[1]):
            m=summary['metrics'][label][str(s+1)]
            errors+=[abs((err[:,:,s]**2).mean()-m['mse']),abs(gr[:,:,s].mean()-m['regret'])]
        if label.startswith('primary'):
            a=label.split('/')[1]
            # The three shared readouts are independent only in technical scoring, not biological origin.
            tech[a]=[float((rep[rows][:,:,0,:,r].max(-1)-np.take_along_axis(rep[rows][:,:,0,:,r],choice[:,:,0,None],-1)[...,0]).mean()) for r in range(rep.shape[-1])]
            same[a]=int((choice[:,:,0]==w['primary/B'][:,:,0].argmax(-1)).sum())
    totals=[];observed=displaced=0.
    for f,te in enumerate(rows):
        tr=np.setdiff1d(np.arange(len(x)),te);co=np.load(out/f'{name}_{f}_weights.npz')
        # Test predictions with exactly saved same-dimensional reader coefficients.
        h,mid,pred=co['x0'],co['mid'],co['pred_oof']
        for arm in 'ABCDEF':
            for t in range(3):
                des=arms.design((h,mid,pred),arm,t,te,te[::-1])
                prefix='primary_'+arm+'_'+str(t)+'_'
                z=co[prefix+'ym']+(des-co[prefix+'m'])@co[prefix+'W']
                errors.append(float(abs(z-w['primary/'+arm][f,:,t]).max()));counts+=1
        if f==0:
            alt=x.copy();alt[te,1:]+=17.
            o1,_,_=arms.pack(x,tr,te,{})
            o2,_,_=arms.pack(alt,tr,te,{})
            displaced=float(abs(o1[2][te]-o2[2][te]).max())
            alt=x.copy();alt[tr[:1],1:]-=9.
            i=tr[0];inner=arms.generator(alt,tr[tr!=i]);orig=arms.generator(x,tr[tr!=i]);query=co['sel']
            observed=float(abs(arms.rolled(orig,x[i],query)-arms.rolled(inner,alt[i],query)).max())
        # Permute origin identity of observed midpoint for D, preserving model and every origin's own H.
        block=np.empty((2,len(x)))
        for ii,i in enumerate(te):
            for j in range(len(x)):
                s=0;prefix='primary_D_0_';fm=arms.design((h,mid,pred),'E',0,np.array([i]),np.array([j]))
                pr=co[prefix+'ym']+(fm-co[prefix+'m'])@co[prefix+'W']
                er=arms.center(pr-y[[i],0]);block[ii,j]=np.mean(er**2)
        totals.append(block)
    permrisks=[]
    for perm in permutations(range(len(x))):
        values=[totals[f][k,perm[i]] for f,te in enumerate(rows) for k,i in enumerate(te)]
        permrisks.append(float(np.mean(values)))
    vlast=np.asarray(permrisks)
    rc=json.loads((out/'summary.json').read_text())[name]['metrics']['primary/D']['1']['mse']
    assert abs(permrisks[0]-rc)<1e-12
    res[name]=dict(numerical_max_error=max(errors),independent_scores=len(errors)-counts,
                   fitted_stage_reader_replays=counts,held_middle_perturbed_F_difference=displaced,
                   oof_train_origins_future_perturbed_before_its_own_generator_difference=observed,
                   first_decision_technical_regret=tech,first_same_choice_as_B=same,
                   descriptive_identity_rank={'full_permutations':len(vlast),'identity_mse':float(rc),
                   'number_as_good_or_better':int((vlast<=rc+1e-13).sum()),'min_mean_mse':float(vlast.min()),'max_mean_mse':float(vlast.max()),'interpretation':'descriptive mapping ranks, some donor samples may be in reader training, not a held-origin-only null test'},
                   primary_RNA_bank_sha256=meta['source_hash'])
(out/'verification.json').write_text(json.dumps(res,indent=1))
print({k:(v['numerical_max_error'],v['descriptive_identity_rank']) for k,v in res.items()})
