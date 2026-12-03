from collections import defaultdict
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from prepare import LUNG,rows,expr
from world import S,HERE,OUTERS

lines=list(S['lines'])
actions=list(zip(S['action_label'],S['dose']))
obs=S['obs_panel']
rawgroups=defaultdict(lambda:defaultdict(list))
allrows=[]
for r in list(rows(LUNG/'raw/dtp2.xlsx'))[2:]:
    format0=str(r[4]).strip().lower()
    key=str(r[1]).strip(),r[2]
    if format0 not in ('upfront','sequential') or key not in actions:continue
    if not all(isinstance(r[j],(float,int)) and np.isfinite(r[j]) for j in (5,6,7)) or r[5]<=0: continue
    seq=int(format0=='sequential'); ai=actions.index(key); value=1-r[6]/r[5]
    rawgroups[str(r[0]),seq,r[5],r[7]][ai].append(value)
    if r[0] in lines:allrows.append([lines.index(r[0]),seq,ai,value,r[5],r[7]])
rawerr=float(np.max(np.abs(np.array(allrows)-S['records'])))
h,g=expr(LUNG/'raw/dtp_rna.gz')
rnaerr=0.; cols=list(S['genes'])
for i,line in enumerate(lines):
    for t,ph in enumerate(('DMSO','osi_acute','osi_DTP','short_wash','long_wash')):
        ids=[j for j,s in enumerate(h) if s.startswith(line+'_'+ph+'_')]
        if ids:
            print('',end='')
            rnaerr=max(rnaerr,float(np.max(np.abs(np.column_stack([g[k][ids] for k in cols])-obs[i,t]))))
        else:assert np.isnan(obs[i,t]).all()
assert rawerr<1e-12 and rnaerr<1.e-6
def group_metrics(line,score,fmt=1):
    hits=[];regrets=[];pairs=[]
    for (name,f,_,_),dic in rawgroups.items():
        if name!=line or f!=fmt or len(dic)<2:continue
        act=list(dic); truth=np.array([np.median(dic[i]) for i in act]); pred=np.asarray(score)[act]
        top=[k for k,v in enumerate(pred) if abs(v-pred.max())<=1e-8]
        hits.append(np.mean(abs(truth[top]-truth.max())<=1e-9))
        regrets.append(float(truth.max()-np.mean(truth[top])))
        v=[]
        for a,b in combinations(range(len(act)),2):
            dt=truth[a]-truth[b]; dp=pred[a]-pred[b]
            if abs(dt)>1.e-10:v.append(.5 if abs(dp)<1.e-8 else float(dt*dp>0))
        if v:pairs.append(np.mean(v))
    return dict(hit=float(np.mean(hits)),regret=float(np.mean(regrets)),pair=float(np.mean(pairs)),groups=len(hits))
def per(i,pred,path):
    d=group_metrics(lines[i],pred[1])
    delta=pred[1]-pred[0]-(S['utility'][i,1]-S['utility'][i,0])
    d['contrast']=float(np.sqrt(np.mean((delta-delta.mean())**2)))
    real=np.mean(obs[i,1:],axis=1)
    d['rna']=np.sqrt(np.mean((real-path)**2,axis=-1)).tolist() if np.isfinite(real).all() else None
    return d
def summary(res):
    out={k:float(np.mean([r[k] for r in res.values()])) for k in ('hit','regret','pair','contrast')}
    v=[r['rna'] for r in res.values() if r['rna'] is not None]
    out['rna']=np.mean(v,axis=0).tolist() if v else None
    out['n']=len(res)
    return out
def kernel(train,test,target,lam):
    x=S['source_all'].astype(float)
    mu=x[train].mean(0); sd=np.maximum(x[train].std(0),.5)
    xt=(x[train]-mu)/sd;xq=(x[test]-mu)/sd
    k=xt@xt.T/x.shape[1];q=xq@xt.T/x.shape[1]
    y=target[train];ym=y.mean(0)
    fit=np.linalg.solve(k+lam*np.eye(len(train)),(y-ym).reshape(len(train),-1))
    return (q@fit).reshape((len(test),)+ym.shape)+ym
def ridge(fr,te,lam):
    u=kernel(fr,te,S['utility'],lam)
    paired=[i for i in fr if np.isfinite(obs[i,0]).all()]
    delta=obs[:,1:].mean(2)-S['source_panel'][:,None]
    p=S['source_panel'][te,None]+kernel(paired,te,delta,lam)
    return u,p
def main():
    data=defaultdict(dict);diff=[];lams={}
    for fold,test in enumerate(OUTERS):
        test=list(test); train=[i for i in range(6) if i not in test]
        for mode in ('open','direct'):
            root=HERE/f'{fold}-{mode}'; stamp=json.loads((root/'test.json').read_text())
            for arm in ('full-37','full-89','rna-37','random-37','v0-37'):
                x=np.load(root/(arm+'.npz'));assert list(x['ids'])==test
                for field in ('pred','skip','swap','restart','unchanged','common','meanpath'):
                    if mode=='direct' and field not in ('pred','common'):continue
                    if arm!='full-37' and field!='pred':continue
                    for j,i in enumerate(test):
                        if field=='restart' and not np.isfinite(obs[i]).all():continue
                        pred=x['common'][j] if field=='meanpath' else x[field][j]
                        path=x['meanpath' if field=='meanpath' else 'path'][j]
                        d=per(i,pred,path)
                        key=mode+'_'+arm+'_'+field;data[key][i]=d
                        if field=='meanpath':continue
                        original=stamp[arm][field][str(i)]
                        for k in ('hit','regret','pair','contrast','rna'):
                            if d[k] is not None:diff.extend(np.abs(np.asarray(d[k])-original[k]).ravel())
        val=[]
        for l in (.03,.3,3.,30.):
            vals=[]
            for i in train:
                if not np.isfinite(obs[i]).all():continue
                uy,yp=ridge([t for t in train if t!=i],[i],l);r=per(i,uy[0],yp[0])
                vals.append(np.mean(r['rna'])+4*r['regret']+.7*r['contrast'])
            val.append((float(np.mean(vals)),l))
        lams[fold]=min(val)[1];u,p=ridge(train,test,lams[fold])
        for j,i in enumerate(test):data['all_gene_ridge'][i]=per(i,u[j],p[j])
    maxdiff=float(max(diff));assert maxdiff<1e-6,maxdiff
    paired={i for i in range(6) if np.isfinite(obs[i]).all()}
    agg={k:summary(r) for k,r in data.items()}
    subset={k:summary({i:v for i,v in r.items() if i in paired}) for k,r in data.items()}
    payload=dict(all=agg,matched=subset,by_line=data,ridge_lambda=lams,
        raw_rows=len(allrows),RNA_groups=int(np.isfinite(obs[:,:,:,0]).sum()),raw_max=rawerr,rna_raw_max=rnaerr,
        scalars=len(diff),max_diff=maxdiff,lines=lines)
    (HERE/'verification.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
    for k,v in agg.items():print(k,*[round(v[m],5) for m in ('hit','regret','contrast')],v['rna'])
if __name__=='__main__':main()
