import hashlib
import json
import os
import sys
import numpy as np
import torch
from pathlib import Path
from world import BASE,CANDIDATES,OUTERS,S,HERE,trained,evaluate,measures,combine

def save(path,val):path.write_text(json.dumps(val,indent=2,allow_nan=False))
def dev(train,config,direct):
    vals=[];vectors=[]
    for g in train:
        if not np.isfinite(S['obs_panel'][g,0,0,0]):continue
        fit=[k for k in train if k!=g]
        m,p=trained(fit,config,'full',direct,37)
        o=evaluate(m,p,fit,[g],direct,False)
        vals.extend(measures([g],o).values())
        vectors.extend([o['pred'].ravel(),o['path'].ravel()])
    return float(combine(vals)),np.concatenate(vectors)
def search(fold,direct):
    test=list(OUTERS[fold]);train=[i for i in range(6) if i not in test]
    label='direct' if direct else 'open'
    out=HERE/f'{fold}-{label}';out.mkdir(exist_ok=True)
    c=BASE.copy();score,v=dev(train,c,direct);base=score;trace=[];allvec=[v.copy()]
    for it,(k,val) in enumerate(CANDIDATES,36):
        cc=dict(c,**{k:val})
        proposal,u=dev(train,cc,direct);change=float(np.max(abs(u-v)));accept=proposal<score-1e-7
        assert change>1e-7,(it,change)
        trace.append(dict(round=it,param=k,value=val,before=score,trial=proposal,accepted=accept,change=change))
        if accept:score,v,c=proposal,u,cc
        allvec.append(u.copy())
        print(fold,label,it,round(proposal,6),accept,flush=True)
    save(out/'lock.json',dict(start=base,selected=score,config=c,rounds=trace,train=train,held=test))
    np.savez_compressed(out/'dev_predictions.npz',candidate=np.stack(allvec))
def confirm(fold,direct):
    test=list(OUTERS[fold]);train=[i for i in range(6) if i not in test]
    label='direct' if direct else 'open';out=HERE/f'{fold}-{label}';lock=json.loads((out/'lock.json').read_text())
    rec={}
    for arm,config,seed in [('full',lock['config'],37),('full',lock['config'],89),('rna',lock['config'],37),
                            ('random',lock['config'],37),('v0',BASE,37)]:
        m,p=trained(train,config,'full' if arm=='v0' else arm,direct,seed)
        preds=evaluate(m,p,train,test,direct,True);key=f'{arm}-{seed}'
        np.savez_compressed(out/(key+'.npz'),ids=test,**preds)
        torch.save(dict(transition=m.native.transition.state_dict(),context=m.ctx.state_dict(),basis=m.basis.state_dict(),drug=m.drug.detach(),read=m.read.state_dict()),out/(key+'.pt'))
        np.savez_compressed(out/(key+'-encoder.npz'),**p['norm'])
        rec[key]={k:measures(test,preds,k) for k in ('pred','skip','swap','restart','unchanged','common')}
    save(out/'test.json',rec)
if __name__=='__main__':
    torch.set_num_threads(1)
    fold=int(sys.argv[1]);direct=sys.argv[2]=='direct'
    if sys.argv[3]=='search':search(fold,direct)
    else:confirm(fold,direct)
