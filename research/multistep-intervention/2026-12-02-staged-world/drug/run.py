"""Run the preregistered, shared-axis retrospective transition experiments."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from prepare import HERE, digest

torch.set_num_threads(1)
SEED = 17
WIDTH = 24
STEPS = 120

def z(x):
    return ((x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-8)).astype('f4')

def rmse(pred,y):
    return np.sqrt(np.mean((pred-y)**2,axis=-1))

def mean_by(x,g):
    return {str(t):float(np.mean(x[g==t])) for t in np.unique(g)}

def macro(pred,y,g):
    return float(np.mean(list(mean_by(rmse(pred,y),g).values())))

def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32)

def net(inputs,outputs):
    return nn.Sequential(nn.Linear(inputs,WIDTH),nn.Tanh(),nn.Linear(WIDTH,outputs))

class Transition(nn.Module):
    def __init__(self, genes, actions):
        super().__init__()
        self.state = net(genes,genes)
        self.action = net(genes+actions,genes)

    def forward(self,x,a):
        return x+self.state(x)+self.action(torch.cat((x,a),dim=1))

def fit(x,a,y,inherit=None,frozen=False):
    torch.manual_seed(SEED)
    model = Transition(x.shape[1],a.shape[1])
    if inherit is not None:
        model.state.load_state_dict(inherit)
    if frozen:
        model.state.requires_grad_(False)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.004,weight_decay=.0001)
    xx,aa,yy=map(tensor,(x,a,y))
    for _ in range(STEPS):
        opt.zero_grad()
        loss=(model(xx,aa)-yy).square().mean()
        loss.backward()
        opt.step()
    return model.eval()

def predict(model,x,a):
    with torch.no_grad():
        return model(tensor(x),tensor(a)).numpy()

def ridge(x,y,alpha):
    return make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='cholesky')).fit(x,y)

def selected_ridge(X,y,source,mask,val,groups):
    best=None
    for alpha in (1.,30.,300.,3000.):
        m=ridge(X[mask],y[mask]-source[mask],alpha)
        score=macro(source[val]+m.predict(X[val]),y[val],groups[val])
        if best is None or score<best[0]:
            best=(score,alpha,m)
    return best[2],best[1]

def development(genes):
    obs=[]
    portable=np.load(HERE/'development-input.npz')
    np.testing.assert_array_equal(portable['genes'],genes)
    for i,prefix in enumerate(['cu_','je_']):
        d={key[len(prefix):]:portable[key] for key in portable.files if key.startswith(prefix)}
        counts=d['cells' if i==0 else 'counts']
        h = d['mean']
        valid = (counts>=10).all(1) & np.isfinite(h).all((1,2))
        if i==0:
            grp=d['experiment']
            donor=d['donor']
            eligible=valid&(d['split']=='train')
            test=valid&(d['split']=='test')
            vgroup=sorted(set(grp[eligible]),key=lambda k:hashlib.sha256(k.encode()).digest())[:3]
            val=eligible&np.isin(grp,vgroup)
        else:
            grp=d['donor']
            donor=np.array([s.split('-')[1].split('_')[0] for s in grp])
            test=valid&(d['unit']=='pool1')
            eligible=valid&(d['unit']=='pool10')&~np.isin(grp,grp[test])
            val=eligible&np.array([hashlib.sha256(k.encode()).digest()[0]<52 for k in grp])
        assert set(grp[eligible]).isdisjoint(grp[test])
        for split,rows in [('train',eligible&~val),('val',val),('test',test)]:
            for j in np.flatnonzero(rows):
                for phase in range(h.shape[1]-1):
                    obs.append((h[j,phase],h[j,phase+1],(0 if i==0 else 3)+phase,str(i)+'/'+grp[j],split,i,donor[j]))
    xs,ys,stage,group,split,source,donor=zip(*obs)
    x,y=z(np.stack(xs)),z(np.stack(ys))
    a=np.eye(5,dtype='f4')[list(stage)]
    group,split,source,donor=map(np.asarray,(group,split,source,donor))
    assert all(len(k)==4 and k.isalpha() for k in donor)
    test_donors=set(donor[split=='test'])
    val_donors=set(donor[split=='val'])-test_donors
    audit=dict(cuomo_manifest_sha256=str(portable['cuomo_manifest_sha256']),unfiltered_train_test_shared_donors=sorted(set(donor[split=='train'])&test_donors),
               unfiltered_train_validation_shared_donors=sorted(set(donor[split=='train'])&set(donor[split=='val'])),
               unfiltered_validation_test_shared_donors=sorted(set(donor[split=='val'])&test_donors))
    split[(split=='train')&np.isin(donor,list(test_donors|val_donors))]='omit'
    split[(split=='val')&np.isin(donor,list(test_donors))]='omit'
    tr,va=split=='train',split=='val'
    audit['kept_donors']={s:sorted(set(donor[split==s])) for s in ['train','val','test']}
    assert set(donor[tr]).isdisjoint(donor[va]) and set(donor[tr]).isdisjoint(test_donors) and set(donor[va]).isdisjoint(test_donors)
    model=fit(x[tr],a[tr],y[tr])
    X=np.c_[x,a]
    lin,alpha=selected_ridge(X,y,x,tr,va,group)
    baseline=np.stack([(y-x)[tr&(a[:,j]>0)].mean(0) for j in range(5)])
    preds=dict(persistence=x,phase_delta=x+a@baseline,ridge=x+lin.predict(X),neural=predict(model,x,a))
    out=dict(ridge_alpha=alpha,stage_edges={},test_group_rmse={},donor_audit=audit)
    for name,i in [('Cuomo',0),('Jerber',1)]:
        rows=(split=='test')&(source==i)
        out['stage_edges'][name]={s:int(np.sum((split==s)&(source==i))) for s in ['train','val','test']}
        out['test_group_rmse'][name]={k:macro(v[rows],y[rows],group[rows]) for k,v in preds.items()}
    te=split=='test'
    np.savez_compressed(HERE/'stage1-test.npz',y=y[te],group=group[te],source=source[te],
                        **{k:v[te] for k,v in preds.items()})
    torch.save(model.state.state_dict(),HERE/'stage1.pt')
    return model.state.state_dict(),out

def actions(bits,dose,hours,omit=''):
    fp=np.asarray(bits,dtype='f4').copy()
    d=np.log10(1+np.asarray(dose,dtype='f4'))[:,None]/4
    t=np.asarray(hours,dtype='f4')[:,None]/72
    if omit=='structure': fp[:]=0
    if omit=='dose': d[:]=0
    if omit=='time': t[:]=0
    return np.column_stack((fp/4,fp*d/4,fp*t/4,d,t,d*t)).astype('f4')

def linear_features(x,a):
    d,t=a[:,-3,None],a[:,-2,None]
    return np.column_stack((x,a,x*d,x*t))

def rank_groups(amp,truth,labels,keys):
    coll=defaultdict(lambda:defaultdict(list))
    for i,(lab,k) in enumerate(zip(labels,keys)):
        coll[k,lab[0],lab[1],lab[3]][float(lab[5])].append(i)
    grouped=defaultdict(list)
    for (k,*_),dd in coll.items():
        if len(dd)<3:continue
        vx,vy=np.array([[amp[ix].mean(),truth[ix].mean()] for ix in dd.values()]).T
        if np.ptp(vx)>0 and np.ptp(vy)>0:
            grouped[k].append(float(spearmanr(vx,vy).statistic))
    return dict(groups=sum(map(len,grouped.values())),drugs=len(grouped),
                rho=float(np.mean([np.mean(v) for v in grouped.values()])) if grouped else None)

def main():
    d=np.load(HERE/'panel.npz')
    x,y=z(d['source']),z(d['target'])
    labs,key,chem,fp=d['labels'],d['drug'],d['chemicals'],d['fp']
    ix={k:i for i,k in enumerate(chem)}
    ids=np.array([ix[k] for k in key])
    fold=ids%5
    doses=labs[:,5].astype(float)
    hours=labs[:,3].astype(float)
    full=actions(fp[ids],doses,hours)
    X=linear_features(x,full)
    state,dev=development(d['genes'])
    results=dict(stage1=dev,folds=[],scores={},paired_bootstrap={},dose_order={})
    names=['persistence','ridge','scratch','transfer','frozen','no_structure','no_dose','no_time','wrong_structure']
    pred={n:np.zeros_like(y) for n in names}
    pred['persistence'][:]=x
    for k in range(5):
        te=fold==k
        va=fold==(k+1)%5
        tr=~(te|va)
        lin,alpha=selected_ridge(X,y,x,tr,va,key)
        pred['ridge'][te]=x[te]+lin.predict(X[te])
        results['folds'].append(dict(fold=k,training_wells=int(tr.sum()),validation_wells=int(va.sum()),
                                     testing_wells=int(te.sum()),testing_drugs=len(set(key[te])),ridge_alpha=alpha))
        for n in ['scratch','transfer','frozen','no_structure','no_dose','no_time']:
            a=actions(fp[ids],doses,hours,n.removeprefix('no_'))
            model=fit(x[tr],a[tr],y[tr],None if n=='scratch' else state,n=='frozen')
            pred[n][te]=predict(model,x[te],a[te])
            if n in ('scratch','transfer'):
                torch.save(model.state_dict(),HERE/f'fold{k}-{n}.pt')
            if n=='transfer':
                out=np.unique(ids[te])
                mapper=dict(zip(out,np.roll(out,1)))
                wrong=actions(fp[[mapper[v] for v in ids[te]]],doses[te],hours[te])
                pred['wrong_structure'][te]=predict(model,x[te],wrong)
        print('fold',k,flush=True)
    for n,v in pred.items():
        errors=rmse(v,y)
        results['scores'][n]=dict(overall=macro(v,y,key),by_drug=mean_by(errors,key),
                                  by_fold={str(k):macro(v[fold==k],y[fold==k],key[fold==k]) for k in range(5)},
                                  by_hour={str(int(t)):macro(v[hours==t],y[hours==t],key[hours==t]) for t in np.unique(hours)})
        results['dose_order'][n]=rank_groups(rmse(v,x),rmse(y,x),labs,key)
    for one,two in [('transfer','scratch'),('transfer','ridge'),('wrong_structure','transfer')]:
        delta=np.array([results['scores'][one]['by_drug'][s]-results['scores'][two]['by_drug'][s] for s in chem])
        boot=np.random.default_rng(67).choice(delta,(1000,len(delta)),replace=True).mean(1)
        results['paired_bootstrap'][f'{one} minus {two}']=dict(mean=float(delta.mean()),limits=np.quantile(boot,[.025,.975]).tolist(),improved=int((delta<0).sum()))
    np.savez_compressed(HERE/'heldout-rna.npz',y=y,drug=key,fold=fold,**pred)
    results['protocol_sha256']=digest(HERE/'PROTOCOL.md')
    (HERE/'stage12.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
