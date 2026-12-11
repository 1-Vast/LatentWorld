"""Carry exact Stage 2A weights into observed late, functional and sequential endpoints."""
from run import (HERE, Transition, actions, digest, linear_features, macro, mean_by,
                 predict, ridge, rmse, selected_ridge, z)
from collections import defaultdict
import json
import numpy as np
from scipy.stats import spearmanr
import torch

def model_for(fold,name):
    model=Transition(64,387)
    model.load_state_dict(torch.load(HERE/f'fold{fold}-{name}.pt',weights_only=True))
    return model.eval()

def chronology(d):
    labels,keys,cells=d['labels'],d['drug'],d['count']
    ids={k:i for i,k in enumerate(d['chemicals'])}
    rows=defaultdict(lambda:defaultdict(list))
    for i,(label,key) in enumerate(zip(labels,keys)):
        if label[0]=='A549':
            rows[key,label[1],float(label[5])][int(float(label[3]))].append(i)
    pairs=sorted(k for k,rr in rows.items() if set(rr)=={24,72})
    def at(hour,field):
        return z(np.stack([np.average(d[field][rows[k][hour]],weights=cells[rows[k][hour]],axis=0) for k in pairs]))
    base24,mid,base72,end=at(24,'source'),at(24,'target'),at(72,'source'),at(72,'target')
    key=np.array([p[0] for p in pairs])
    dose=np.array([p[2] for p in pairs])
    ix=np.array([ids[k] for k in key])
    fp=d['fp'][ix]
    fold=ix%5
    a24,a48,a72=[actions(fp,dose,np.full(len(key),t)) for t in (24,48,72)]
    X=linear_features(mid,a48)
    predictions={n:np.zeros_like(end) for n in ['mid_persistence','base24_persistence','base72_persistence',
                'same_input_direct','concurrent_control_direct','measured_restart','scratch_rollout','transfer_rollout']}
    predictions.update(mid_persistence=mid,base24_persistence=base24,base72_persistence=base72)
    alphas=[]
    for k in range(5):
        te,va=fold==k,fold==(k+1)%5
        tr=~(te|va)
        model,alpha=selected_ridge(X,end,mid,tr,va,key)
        alphas.append(alpha)
        predictions['measured_restart'][te]=mid[te]+model.predict(X[te])
        for name in ('scratch','transfer'):
            prior=model_for(k,name)
            first=z(predict(prior,base24[te],a24[te]))
            predictions[name+'_rollout'][te]=first+model.predict(linear_features(first,a48[te]))
            if name=='transfer':
                predictions['same_input_direct'][te]=predict(prior,base24[te],a72[te])
                predictions['concurrent_control_direct'][te]=predict(prior,base72[te],a72[te])
    np.savez_compressed(HERE/'chronology.npz',keys=key,pairs=np.array(pairs,dtype=str),fold=fold,y=end,**predictions)
    return dict(pairs=len(pairs),drugs=len(set(key)),folds=[len(set(key[fold==k])) for k in range(5)],alphas=alphas,
                macro_rmse={n:macro(v,end,key) for n,v in predictions.items()})

def function(d):
    labs,key,chem=d['labels'],d['drug'],d['chemicals']
    x,y=z(d['source']),z(d['target'])
    ids={k:i for i,k in enumerate(chem)}
    midx=np.array([ids[k] for k in key])
    dose=labs[:,5].astype(float)
    hours=labs[:,3].astype(float)
    a=actions(d['fp'][midx],dose,hours)
    ixlist=[]; tags=[]; targets=[]; measured=[]
    for line,k,value in d['functional']:
        rows=np.flatnonzero((key==k)&(labs[:,0]==line)&(hours==24))
        if not len(rows):continue
        diff=np.abs(np.log(dose[rows]/2500))
        rows=rows[np.isclose(diff,diff.min())]
        assert len(set(dose[rows]))==1
        ixlist.append(rows);tags.append((line,k));targets.append(float(value));measured.append(float(dose[rows[0]]))
    line,kk=np.array(tags).T
    target=np.array(targets)
    fid=np.array([ids[k] for k in kk])
    ids_by_line=sorted(set(line))
    base=np.column_stack((np.eye(len(ids_by_line))[[ids_by_line.index(l) for l in line]],d['fp'][fid]))
    fold=fid%5
    predictions={n:np.zeros(len(target)) for n in ['line_mean','structure','scratch_rna','transfer_rna','observed_rna']}
    choices={}
    for h in range(5):
        te,va=fold==h,fold==(h+1)%5
        tr=~(te|va)
        for l in ids_by_line:
            predictions['line_mean'][te&(line==l)]=target[tr&(line==l)].mean()
        f={'structure':base}
        for name in ['scratch','transfer','observed']:
            responses=y-x if name=='observed' else predict(model_for(h,name),x,a)-x
            f[name+'_rna']=np.column_stack((base,[np.mean(responses[rows],axis=0) for rows in ixlist]))
        for n,X in f.items():
            # Selection on disjoint validation parent drugs, equal weight per drug.
            best=None
            for alpha in [1.,30.,300.,3000.]:
                m=ridge(X[tr],target[tr],alpha)
                score=np.mean(list(mean_by((m.predict(X[va])-target[va])**2,kk[va]).values()))
                if best is None or score<best[0]:
                    best=(score,alpha,m)
            choices.setdefault(n,[]).append(best[1])
            predictions[n][te]=best[2].predict(X[te])
    result={}
    for n,v in predictions.items():
        within={}
        for l in ids_by_line:
            # Aggregate within held-out folds so line-mean scores cannot rank drugs through fold offsets.
            corr=[]
            for h in range(5):
                use=(line==l)&(fold==h)
                if use.sum()>2 and np.ptp(v[use])>1e-12:
                    corr.append(float(spearmanr(v[use],target[use]).statistic))
            within[l]=float(np.mean(corr)) if corr else None
        result[n]=dict(drug_equal_rmse=float(np.sqrt(np.mean(list(mean_by((v-target)**2,kk).values())))),
                       within_line_then_fold_spearman=within)
    np.savez_compressed(HERE/'functional-test.npz',label=target,line=line,drug=kk,fold=fold,rna_dose=measured,**predictions)
    return dict(n=len(kk),drugs=len(set(kk)),by_line={l:int((line==l).sum()) for l in ids_by_line},
                rna_dose_nm=sorted(set(measured)),prism_dose_nm=2500,alphas=choices,scores=result)

def sequence(d):
    geo=z(d['geo'])
    ctl,first=geo[:,0],geo[:,1]
    target=geo[:,2:4]
    fps=d['geo_fp']
    a1=actions(np.repeat(fps[:1],2,axis=0),[2000,2000],[72,72])
    withdraw=actions(np.zeros((2,128)),[0,0],[72,72])
    a2=actions(np.repeat(fps[1:],2,axis=0),[10000,10000],[72,72])
    predictions={}
    first_scores={}
    for n in ['scratch','transfer']:
        paths=defaultdict(list)
        first_error=[]
        for h in range(5):
            model=model_for(h,n)
            initial=predict(model,ctl,a1)
            first_error.append(rmse(initial,first).tolist())
            for mode,start in [('direct',ctl),('open',z(initial)),('restart',first)]:
                paths[mode].append(np.stack([predict(model,start,last) for last in [withdraw,a2]],axis=1))
        for m,arr in paths.items():
            predictions[n+'_'+m]=np.stack(arr)
        first_scores[n]=first_error
    for n,values in [('other_number_same_path',target[::-1]),('measured_mid_persistence',np.repeat(first[:,None],2,axis=1)),
                     ('control_persistence',np.repeat(ctl[:,None],2,axis=1))]:
        predictions[n]=np.repeat(values[None],5,axis=0)
    predictions['transfer_open_wrong_last']=predictions['transfer_open'][:,:,::-1]
    scores={}
    for n,v in predictions.items():
        err=rmse(v,target[None])
        contrast=rmse(v[:,:,1]-v[:,:,0],target[None,:,1]-target[None,:,0])
        scores[n]=dict(withdraw=float(err[:,:,0].mean()),sequential=float(err[:,:,1].mean()),
                       branch_difference=float(contrast.mean()),by_number=err.mean(0).tolist(),by_fold=err.mean(1).tolist())
    props=json.loads((HERE/'geo-pubchem.json').read_text())['PropertyTable']['Properties']
    np.savez_compressed(HERE/'sequence-test.npz',y=target,**predictions)
    return dict(first_step_rmse_by_fold_number=first_scores,score=scores,
                number_labels=[1,2],stage2a_drugs=len(d['chemicals']),
                shared_drugs=sorted(set(d['chemicals'])&set(d['geo_key'])),
                stage2a_lines=sorted(set(d['labels'][:,0])),geo_line='A375',
                cid=[p['CID'] for p in props],structure_representation='Oxaliplatin full PubChem disconnected metal representation, no salt stripping',
                first_step='2 uM I-BET726, 72 h',second_step='withdrawal or 10 uM oxaliplatin, 72 h',
                direct='one application of fixed last-action transition to NC')

def main():
    d=np.load(HERE/'panel.npz')
    results=dict(chronology=chronology(d),prism=function(d),geo=sequence(d))
    results['weight_hashes']={p.name:digest(p) for p in sorted(HERE.glob('*.pt'))}
    results['protocol_sha256']=digest(HERE/'PROTOCOL.md')
    (HERE/'endpoints.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
