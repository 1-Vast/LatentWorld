"""Evaluate retrospectively measured schedule outcomes; one cell line, nine history folds."""
import re, json, csv, sys
import numpy as np
from pathlib import Path
from sheets import rows
def unpack():
    records=list(rows("raw/tnbc-27418406.xlsx"))
    mid, finals = {}, []
    for row in records:
        if len(row)<16 or not row[0]: continue
        times=tuple(int(t) for t in re.findall(r'(\d+)\s*d\s*[TR]',str(row[0])))
        if len(times)<2: continue
        vals=np.array([np.nan if isinstance(v,str) and "*" in v else float(v) for v in row[1:16]]).reshape(5,3)
        if np.min(np.isfinite(vals).sum(1))<2 or vals[0].mean()<=0: raise ValueError(row[0])
        y=np.nanmean(vals,axis=1)/vals[0].mean()-1.0
        # Original columns: vehicle, AA, BB, AB, BA.
        if len(times)==2:
            mid[times]=dict(A=float((y[1]+y[3])/2),B=float((y[2]+y[4])/2),
                            duplicateA=float(abs(y[1]-y[3])),duplicateB=float(abs(y[2]-y[4])))
        else:
            t1,r1,t2=times[:3]
            r2=times[3] if len(times)==4 else 0
            for k,i in [('AA',1),('AB',3),('BA',4),('BB',2)]: finals.append((t1,r1,t2,r2,k[0],k[1],float(y[i])))
    return mid,finals
def one(s): return np.array([int(s=='A'),int(s=='B')])
def seg(t,r): return np.array([1,t/3,r/10,(t/3)*(r/10),np.sqrt(r/10)])
def ridge(X,y):
    X=np.array(X); y=np.array(y)
    xm=X.mean(0); ym=y.mean()
    w=np.linalg.solve((X-xm).T@(X-xm)+np.eye(X.shape[1]),(X-xm).T@(y-ym))
    return lambda x:float((x-xm)@w+ym)
def first(t,r,a): return np.kron(one(a),seg(t,r))
def feat(row,s,mode):
    t,r,u,v,a,b,_=row; p=seg(t,r); q=seg(u,v); z=np.kron(one(b),q)
    if mode=='last': return z
    if mode=='direct': return np.r_[z,np.kron(one(a),p),np.kron(np.kron(one(a),one(b)),np.r_[p,q,p[1:3]*q[1:3]])]
    # Fully observed first drug identity allowed to all siblings. Predict treatment response with same transfer.
    return np.r_[z,np.kron(one(a),p),np.kron(one(b),np.r_[p[1:],s*q]),s]
def scores(y,p):
    y,p=np.asarray(y),np.asarray(p)
    nz=abs(y)>1e-12
    return {'n':len(y),'rmse':float(np.mean((y-p)**2)**.5),'sign_accuracy':float(np.mean((np.sign(y[nz])*np.sign(np.where(abs(p[nz])<1e-12,0,p[nz]))+1)/2)) if nz.any() else None,'empirical_abs':float(np.mean(abs(y)))}
def evaluate():
    mid,final=unpack(); pred=[]
    for hold in sorted(mid):
        other=[k for k in mid if k!=hold]
        get=ridge([first(t,r,a) for t,r in other for a in 'AB'],[mid[t,r][a] for t,r in other for a in 'AB'])
        train=[r for r in final if r[:2]!=hold]
        flast=ridge([feat(r,0,'last') for r in train],[r[-1] for r in train])
        fdirect=ridge([feat(r,0,'direct') for r in train],[r[-1] for r in train])
        model=ridge([feat(r,mid[r[:2]][r[4]],'shared') for r in train],[r[-1] for r in train])
        for r in (r for r in final if r[:2]==hold):
            a=r[4]; alt='B' if a=='A' else 'A'
            z,zalt=get(first(*hold,a)),get(first(*hold,alt))
            vals=[flast(feat(r,0,'last')),fdirect(feat(r,0,'direct'))]
            vals += [model(feat(r,k,'shared')) for k in [z,(z+zalt)/2,zalt,mid[hold][a]]]
            pred.append(list(r)+vals)
    names=['last','direct','open','common_middle','swapped','observed']
    output={}
    for j,n in enumerate(names,7):
        d={tuple(r[:6]):(r[6],r[j]) for r in pred}
        sets={k:[] for k in ['equal_time_reverse','unequal_time_reverse','second_choice','fixed_last_history']}
        for h in sorted({k[:4] for k in d}):
            def v(s):return np.array(d[(*h,*s)])
            sets['equal_time_reverse' if h[0]==h[2] else 'unequal_time_reverse'].append(v('AB')-v('BA'))
            for s in 'AB':
                sets['second_choice'].append(v(s+'A')-v(s+'B'))
                sets['fixed_last_history'].append(v('A'+s)-v('B'+s))
        output[n]={k:scores(*np.array(vals).T) for k,vals in sets.items()}
        output[n]['endpoint']=scores(*np.array(list(d.values())).T)
    with open('functional_predictions.csv','w') as f:
        w=csv.writer(f);w.writerow(['first_d','first_recovery','second_d','second_recovery','a','b','y',*names]);w.writerows(pred)
    out={'n_cell_lines':1,'n_folds':len(mid),'prefix_column_disagreement_max':max(v[k] for v in mid.values() for k in ['duplicateA','duplicateB']),'scores':output,'metric':'mean unflagged CTG divided by mean vehicle CTG minus one, tie-aware sign accuracy'}
    Path('functional_scores.json').write_text(json.dumps(out,indent=2))
    for n,k in output.items(): print(n,[(e,round(x['rmse'],3),round(x['sign_accuracy'],3)) for e,x in k.items()])
if __name__=='__main__': evaluate()
