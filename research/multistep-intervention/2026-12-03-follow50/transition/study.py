import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve
PROJ=Path(__file__).resolve().parent
OLD=Path('/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK')
sys.path.insert(0,str(OLD))
import experiment as ex
from experiment import x,y,a,b,f,drug,h,dose,bg,rep,role,fp,mo,tani,outer,contrasts
prev=json.loads(str(np.load(OLD/'weights.npz')['config']))
halves=np.load(OLD/'halves.npz')
def cut(word,drugs,n):
    return np.array_split(sorted(set(drugs),key=lambda d:hashlib.sha256((word+str(d)).encode()).digest()),n)
def strat(word,drugs,n):
    paired=set(drug[a])&set(drugs)
    one=cut(word,paired,n);two=cut(word,set(drugs)-paired,n)
    return [np.array(list(aa)+list(bb)) for aa,bb in zip(one,two)]
def savej(file,d):Path(file).write_text(json.dumps(d,indent=2,allow_nan=False))
def region(i):
    ispair=np.isin(a,i)&np.isin(b,i)
    return np.flatnonzero(ispair)
def indices(j, subset):return np.flatnonzero(np.isin(j,subset))
def basefit(tr):
    B=ex.Study(tr)
    return B,B.run(prev)
def oldpredict(core,j,S,H):
    return core[0].p(core[1],j,prev,S,H)
def bundle(indices,S,H,mem,event,old):
    return dict(j=indices,s=S,h=H,m=mem,e=event,old=old)
def raw(core,j,S,dt,mem,event):
    return bundle(j,S,dt,mem,np.full(len(j),event),oldpredict(core,j,S,dt))
def concat(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
def trainrows(core,tr):
    k=region(tr);i,j=a[k],b[k]
    o=raw(core,tr,x[tr],h[tr],np.zeros_like(x[tr]),0)
    mid=oldpredict(core,i,x[i],h[i])
    real=raw(core,j,y[i],h[j]-h[i],y[i]-x[i],1)
    gen=raw(core,j,mid,h[j]-h[i],mid-x[i],1)
    return o,real,gen
def maps():
    from itertools import combinations
    lookup={};ab=[]
    for group in np.unique(f['group']):
        ii=np.flatnonzero(f['group']==group)
        for dd in np.unique(dose[ii]):
            seen={}
            for row in ii[dose[ii]==dd]:seen.setdefault(drug[row],row)
            for u,v in combinations(sorted(seen),2):
                i,j=seen[u],seen[v];ab.append((i,j))
                lookup.setdefault((bg[i],dd,h[i],u,v),{}).setdefault(rep[i],(i,j))
    within=[];other={}
    for (g,d,t,u,v),records in lookup.items():
        if set(records)>={'rep1','rep2'}:
            rr=records['rep1']+records['rep2'];within.append(rr);other.setdefault((d,t,u,v),[]).append(rr)
    cross=[]
    for rows in other.values():
        for p,q in combinations(rows,2):cross.append(p[:2]+q[:2]+p[2:]+q[2:])
    return np.array(within),np.array(cross),np.array(ab)
WITHIN,CROSS,PAIRS=maps()
def groupscore(s,t,g):
    return float(np.mean([np.mean((s[g==k]-t[g==k])**2) for k in np.unique(g)]))
def select_cases(family,ii):
    lookup=np.full(len(y),-1);lookup[ii]=np.arange(len(ii));loc=lookup[family];return loc[(loc>=0).all(1)]
def summary(ii,pi,single,end):
    a1=select_cases(WITHIN,ii);a2=select_cases(CROSS,ii)
    def err(ids):
        if len(ids)==0:return None
        return float(np.mean((contrasts(single,ids)-contrasts(y[ii],ids))**2))
    return [groupscore(end,y[b[pi]],drug[b[pi]]) if len(pi) else None,err(a1),err(a2),groupscore(single,y[ii],drug[ii])]
def objective(vals,ref):
    w=np.array([.40,.25,.20,.15]);ok=np.array([v is not None for v in vals]);return float(np.average(np.array(vals,dtype=float)[ok]/np.maximum(np.array(ref,dtype=float)[ok],1e-12),weights=w[ok]))
START=dict(on=0,lam=5.,event=0.,context=0.,action=0.,near=0.,state=0.,bilinear=0.,local=0.,memory=0.,interaction=0.,roll=0.,reliable=0.,balance=0.,rank=0.,support=0.)
CANDIDATES=[
('out-of-compound calibration',{'on':1}),('arrival vs continuing residual',{'event':1.}),('line-specific residual',{'context':.7}),('action/dose spectral calibration',{'action':.7}),('local action-neighbour calibration',{'near':.8}),('replicate-agreed state axes',{'state':.75}),('bounded RNA-state/action residual',{'bilinear':.8}),('background-dependent action residual',{'local':.75}),('first-step RNA innovation memory',{'memory':.8}),('memory-by-current-action',{'interaction':.65}),('exposure to corrected synthetic middles',{'roll':.65}),('repeat-agreement output weighting',{'reliable':.60}),('compound-macro training weights',{'balance':.70}),('spectral shrinkage of output error',{'rank':.65}),('action-support-dependent extrapolation',{'support':.70})]
class Calibrator:
    def __init__(self,tr,core):
        self.tr=tr;self.core=core;self.cf=core[0];self.dtype=float
        smooth=self.cf.refs
        cal=halves['target'][tr];var=((cal[:,0]-cal[:,1])**2).mean(0).clip(.0001)
        effects=y[tr]-x[tr]
        by={}
        for i in tr:by.setdefault((bg[i],drug[i],dose[i],h[i]),{}).setdefault(rep[i],[]).append(i)
        d0=[];d1=[]
        for dd in by.values():
            if 'rep1' in dd and 'rep2' in dd:
                d0.append((y[dd['rep1']]-x[dd['rep1']]).mean(0));d1.append((y[dd['rep2']]-x[dd['rep2']]).mean(0))
        if len(d0)>=10:
            A,B=np.stack(d0),np.stack(d1);A-=A.mean(0);B-=B.mean(0);cov=(A.T@B+B.T@A)/(2*len(A))
        else:cov=np.cov(effects.T)
        d,V=np.linalg.eigh(cov);self.axis=V[:,-8:];self.signal=d.clip(0);self.V=V
        self.scale=((x[tr]-self.cf.ref(bg[tr])[1])@self.axis).std(0).clip(.1)
        self.reli=np.clip(np.diag(cov)/(np.diag(cov).clip(0)+.25*var),0,1)
        self.output=(V*(d.clip(0)/(d.clip(0)+np.median(var)*.30)))@V.T
    def design(self,r,c):
        j,S,H,m,e=r['j'],r['s'],r['h'],r['m'],r['e'][:,None]
        B,refs=self.cf.ref(bg[j]);q=(dose[j]/(dose[j]+.35))[:,None];dt=(H/24)[:,None];time=1-np.exp(-dt)
        k=tani(fp[j],self.cf.fp);l=tani(mo[j],self.cf.mo);u=np.c_[k@self.cf.cf,l@self.cf.cm]@self.cf.ua
        axis=np.tanh(((S-refs)@self.axis)/self.scale);memory=np.tanh((m@self.axis)/self.scale)
        cols=[np.ones((len(j),1)),q,time,.20*np.tanh(((S-self.cf.mu)@self.cf.axis))]
        def add(key,data):
            if c[key]:cols.append(c[key]*data)
        add('event',np.c_[e,e*q,e*time]);add('context',B)
        add('action',q*u);add('near',q*k**3)
        add('state',axis);add('bilinear',outer(axis,q*u)/3);add('local',outer(B,q*u))
        add('memory',memory);add('interaction',outer(memory,q*u)/3)
        return time*np.column_stack(cols),np.maximum(k.max(1),l.max(1))[:,None]
    def fit(self,rows,c):
        if not c['on']:return None
        X,support=self.design(rows,c);j=rows['j'];e=rows['e'];weights=np.ones(len(j))
        for ev,total in [(0,1.),(1,.8)]:
            ix=e==ev
            if not ix.any():continue
            g,rev,counts=np.unique(drug[j[ix]],return_inverse=True,return_counts=True)
            unit=(1-c['balance'])+c['balance']*ix.sum()/(len(g)*counts[rev])
            weights[ix]=total*len(self.tr)*unit/ix.sum()
        W=weights[:,None];target=y[j]-rows['old']
        return solve(X.T@(W*X)+c['lam']*np.eye(X.shape[1]),X.T@(W*target),assume_a='pos')
    def predict(self,rows,c,coef):
        if coef is None:return rows['old'].copy()
        P,s=self.design(rows,c);adj=P@coef
        if c['reliable']:adj*=1-c['reliable']*(1-self.reli)
        if c['rank']:adj=(1-c['rank'])*adj+c['rank']*(adj@self.output)
        return rows['old']+(1-c['support']*(1-s))*adj
class Fold:
    def __init__(self,tr):
        self.tr=np.asarray(tr);self.core=basefit(tr);self.cal=Calibrator(tr,self.core);self.sub=[];self.oof=[]
        for held in strat('cal/crossfit1/',drug[tr],3):
            inc=tr[~np.isin(drug[tr],held)];ii=tr[np.isin(drug[tr],held)];bcore=basefit(inc);bc=Calibrator(inc,bcore)
            self.sub.append((ii,bc,concat(trainrows(bcore,inc))))
            self.oof.append(trainrows(bcore,ii))
        self.bank=concat([r for group in self.oof for r in group])
    def fit(self,c):
        if not c['on']:return None
        if not c['roll']:return self.cal.fit(self.bank,c)
        rows=[]
        for (ii,bc,inbank),(one,real,gen) in zip(self.sub,self.oof):
            s=bc.fit(inbank,c);pr=bc.predict(one,c,s);pi=region(ii)
            loc=dict(zip(ii,range(len(ii))));mi=pr[[loc[k] for k in a[pi]]]
            nxt=raw(bc.core,b[pi],mi,h[b[pi]]-h[a[pi]],mi-x[a[pi]],1)
            # Mix actual generated trajectories, without averaging their RNA with the target.
            rows.extend([one,real,gen,nxt])
        return self.cal.fit(concat(rows),c)
    def take(self,ii,c,coef,controls=False):
        core=self.core;pi=region(ii);i,j=a[pi],b[pi]
        def apply(ids,s,dt,mem,e):return self.cal.predict(raw(core,ids,s,dt,mem,e),c,coef)
        single=apply(ii,x[ii],h[ii],np.zeros_like(x[ii]),0);mapping={v:k for k,v in enumerate(ii)}
        idx=np.array([mapping[k] for k in i],int);mid=single[idx]
        def advance(m):return apply(j,m,h[j]-h[i],m-x[i],1)
        out={'single':single,'open':advance(mid) if len(pi) else np.empty((0,x.shape[1]))}
        if controls and len(pi):
            trpi=region(self.tr);ti=a[trpi]
            tm=apply(ti,x[ti],h[ti],np.zeros_like(x[ti]),0)-x[ti]
            cm=np.broadcast_to(tm.mean(0),mid.shape)
            other=[];mate=[];eligible=[]
            for k,row in enumerate(i):
                z=np.flatnonzero((bg[i]==bg[row])&(rep[i]==rep[row])&(drug[i]!=drug[row]))
                other.append(z[np.argmin(np.abs(np.log(dose[i[z]]/dose[row])))] if len(z) else k)
                z=np.flatnonzero((bg[i]==bg[row])&(rep[i]!=rep[row])&(drug[i]==drug[row])&(dose[i]==dose[row]))
                mate.append(z[0] if len(z) else k);eligible.append(bool(len(z)))
            out.update(mid=mid,carry=advance(x[i]),common=advance(x[i]+cm),restart=advance(y[i]),swapped=advance(x[i]+(mid-x[i])[other]),swap_rep=advance(x[i]+(mid-x[i])[mate]),mate=np.array(eligible),straight=apply(j,x[i],h[j],np.zeros_like(x[i]),0))
        return out
    def persist(self,file,c,co):
        z=self.core[0]
        np.savez_compressed(file,train=self.tr,coef=np.array([]) if co is None else co,base=self.core[1],
                      root_source=self.cal.cf.mu,refs=z.refs,original_axes=z.axis,fp=z.fp,mo=z.mo,cf=z.cf,cm=z.cm,ua=z.ua,
                      bglevels=z.bglevels,center=z.center,config=json.dumps(c),axes=self.cal.axis,scale=self.cal.scale,
                      reliability=self.cal.reli,output=self.cal.output)
