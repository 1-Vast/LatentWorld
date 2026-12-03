import hashlib,json,itertools
from pathlib import Path
import numpy as np
from model import Data,objective,measure
from run import OUTER
from study import ROOT,dump
D=Data()
def profile(assay):return D.seq if assay=='other_sequential' else D.aux[0 if assay=='upfront' else 1]
def run_group(tr,target,support_owner,block,table,budget,lam,gain,seed):
    a=block['a'];avail=sorted(set(range(D.seq.shape[1]))-set(a))
    ordered=sorted(avail,key=lambda v:hashlib.sha256(f'{seed}:{v}'.encode()).digest())
    ids=ordered[:budget];assert not set(ids)&set(a)
    tr=list(tr);yy=D.seq[tr][:,a];ym=yy.mean(0)
    Y=yy-ym;Y-=Y.mean(1,keepdims=True)
    X=table[tr][:,ids].copy();qm=table[support_owner,ids].copy()
    mu=X.mean(0);ds=X.std(0).clip(.12);X=(X-mu)/ds;qm=(qm-mu)/ds
    K=X@X.T/len(ids);q=qm@X.T/len(ids)
    w=q@np.linalg.inv(K+np.eye(len(tr))*lam)
    return ym+gain*w@Y
def scores(tr,target,owners,table,budget,lam,gain):
    result=[];pred=[];err=0.
    for group in D.blocks[target]:
        use=[0] if budget>=17 else range(6)
        per_mask=np.array([np.mean([run_group(tr,target,o,group,table,budget,lam,gain,s) for o in owners],0) for s in use])
        obs=np.array(group['y'])
        result.append(np.mean([measure(obs,p) for p in per_mask],0));pred.append(per_mask)
    return np.mean(result,0),pred
def main():
    archive={};summary={};by_line={}
    for assay,bud in itertools.product(('mono','upfront','other_sequential'),(3,17)):
        table=profile(assay);label=assay+'_'+str(bud);allrows=[]
        for fold,tr,he in OUTER:
            opts=[]
            for lam,gain in itertools.product((.1,1.,5.),(.15,.55,1.)):
                v=np.mean([scores([u for u in tr if u!=g],g,[g],table,bud,lam,gain)[0] for g in tr],0)
                opts.append((objective(v),lam,gain))
            _,lam,gain=min(opts)
            for g in he:
                wrong=[o for o in he if o!=g] or list(tr)
                row={}
                for mode,who in [('own',[g]),('wrong',wrong),('common',[g])]:
                    mt,p=scores(tr,g,who,table,bud,lam,gain if mode!='common' else 0.)
                    row[mode]=mt
                    for i,pred in enumerate(p):archive[f'{label}_{fold}_{g}_{mode}_{i}']=pred
                allrows.append((g,row))
        by_line[label]={}
        for g in range(7):
            by_line[label][str(g)]={k:np.mean([r[k] for h,r in allrows if h==g],0).tolist() for k in ('own','wrong','common')}
        summary[label]={tag:{k:np.mean([by_line[label][str(g)][k] for g in gl],0).tolist() for k in ('own','wrong','common')} for tag,gl in [('six',range(6)),('seven',[6])]}
    np.savez_compressed(ROOT/'test/support_fixed.npz',**archive);dump('support_fixed.json',dict(scores=summary,by_line=by_line))
if __name__=='__main__':main()
