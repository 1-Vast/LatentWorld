"""A phase-amplitude posterior with an explicitly composable nonlinear clock."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist


OMEGA=np.pi/12
OFFSETS=np.array([-5.,-3.,-1.,1.,3.,5.])
AMPS=np.array([.5,1.,1.5])
TAU=[.12,.5,2.]
WARPS=[-.65,0.,.65]


def fourier(phi):
    return np.stack([np.cos(phi),np.sin(phi),np.cos(2*phi),np.sin(2*phi)],axis=-1)


def advance(phi, h, q):
    if np.all(q==0):
        return phi+OMEGA*h
    target=phi+q*np.sin(phi)+OMEGA*h
    now=target.copy()
    for _ in range(7):
        now -= (now+q*np.sin(now)-target)/(1+q*np.cos(now))
    return now


def windows(g, seg, t):
    out=[]
    for donor,stage in sorted(set(zip(g,seg))):
        ids=np.flatnonzero((g==donor)&(seg==stage))
        ids=ids[np.argsort(t[ids])]
        assert np.min(np.diff(t[ids]),initial=1)>0
        for j,a in enumerate(ids):
            cand=ids[j+2:]
            cand=cand[(t[cand]-t[a]>=3.75)&(t[cand]-t[a]<=12.5)]
            if not len(cand):
                continue
            for c in np.unique([cand[np.argmin(abs(t[cand]-t[a]-h))] for h in (6,10)]):
                middle=ids[(t[ids]>t[a])&(t[ids]<t[c])]
                b=middle[np.argmin(abs(t[middle]-(t[a]+t[c])/2))]
                out.append((a,b,c))
    return np.array(out)


class Clock:
    def __init__(self,z,groups,phase,when,seg,train,win):
        X=z[train]
        self.mean=np.nanmean(X,axis=0)
        self.mean=np.nan_to_num(self.mean)
        self.scale=np.maximum(np.nan_to_num(np.nanstd(X,axis=0)),.05)
        self.z=np.nan_to_num((z-self.mean)/self.scale)
        self.phase,self.time=phase,when
        self.bin=(np.floor((phase%24)/12)*12+6)*OMEGA
        st=np.column_stack([groups,seg])
        h=fourier(phase*OMEGA); hcent=h.copy(); xc=self.z.copy()
        for donor,stage in sorted(set(map(tuple,st[train]))):
            ix=train[(groups[train]==donor)&(seg[train]==stage)]
            hcent[ix]-=hcent[ix].mean(0)
            xc[ix]-=xc[ix].mean(0)
        design=hcent[train]
        self.coef=np.linalg.solve(design.T@design+2*np.eye(4),design.T@xc[train])
        self.intercept=(self.z[train]-h[train]@self.coef).mean(0)
        self.keep=np.argsort(-np.var(design@self.coef,0)/np.maximum(xc[train].var(0),.04))[:64]
        v=self.z-(self.intercept+h@self.coef)
        self.retain=[]
        for left,right in ((0,8),(8,20)):
            a,_,b=win.T; use=(when[b]-when[a]>=left)&(when[b]-when[a]<right)
            vv,ww=v[a[use]],v[b[use]]
            global_s=(vv*ww).sum()/max((vv**2).sum(),1e-10)
            by_gene=((vv*ww).sum(0)+2*global_s)/((vv**2).sum(0)+2)
            self.retain.append(np.clip(.5*by_gene+.5*global_s,0,1))

    def distribution(self,rows,temp,personal=True,hard=False,amp=True):
        z=self.z[rows]
        amplitudes=AMPS if amp else np.array([1.])
        pa=(self.bin[rows,None]+OFFSETS[None,:]*OMEGA).repeat(len(amplitudes),1)
        aa=np.tile(amplitudes,len(OFFSETS))
        prior=np.tile(np.array([.25,.5,.25]) if amp else [1.],len(OFFSETS))
        expected=aa[None,:,None]*(fourier(pa)@self.coef[:,self.keep])
        dist=np.mean((z[:,None,self.keep]-self.intercept[self.keep]-expected)**2,axis=2)
        logits=(-dist/temp if personal else np.zeros_like(dist))+np.log(prior)[None,:]
        weight=np.exp(logits-logits.max(1)[:,None]);weight/=weight.sum(1)[:,None]
        if hard:
            w=np.zeros_like(weight);w[np.arange(len(w)),weight.argmax(1)]=1.;weight=w
        return pa,aa,weight

    def predict(self,win,temp,warp,personal=True,hard=False,amp=True,swap=None,skip=False):
        a,b,c=win.T
        pa,aa,w=self.distribution(a,temp,personal,hard,amp)
        if swap is not None:
            _,_,w=self.distribution(swap,temp,personal,hard,amp)
        h=self.time[c]-self.time[a]
        q=warp*(aa-1)
        ph=advance(pa,(self.time[b]-self.time[a])[:,None],q)
        end=advance(ph,(self.time[c]-self.time[b])[:,None],q)
        one=advance(pa,h[:,None],q)
        assert np.max(abs(end-one))<1e-9
        starts=(fourier(pa)*(w*aa)[:,:,None]).sum(1)@self.coef
        if skip:
            # Reassign a fresh oscillator from the coarse start prior, preserving the own RNA residual.
            _,_,w=self.distribution(a,temp,False,False,amp)
        ends=(fourier(end)*(w*aa)[:,:,None]).sum(1)@self.coef
        shrink=np.asarray(self.retain)[(h>=8).astype(int)]
        return (self.intercept+ends+(self.z[a]-self.intercept-starts)*shrink)*self.scale+self.mean


def direct(model,tr,te,kind,lam):
    a,_,b=tr.T; qa,_,qb=te.T
    z=model.z
    def phase_features(ix,jx):
        phase=model.bin[ix]; h=model.time[jx]-model.time[ix]
        return np.column_stack([np.ones(len(ix)),fourier(phase),fourier(phase+OMEGA*h),h/12])
    f,g=phase_features(a,b),phase_features(qa,qb)
    coeff=np.linalg.solve(f.T@f+np.eye(f.shape[1]),f.T@z[b])
    src=np.linalg.solve(f.T@f+np.eye(f.shape[1]),f.T@z[a])
    target=z[b]-f@coeff; x=z[a]-f@src; qx=z[qa]-g@src
    slope=((x*target).sum(0)+5*.5)/((x*x).sum(0)+5)
    base=g@coeff+qx*slope
    if kind=='harmonic':
        return base*model.scale+model.mean
    u=np.concatenate((x/np.sqrt(x.shape[1]),f[:,1:]/np.sqrt(f.shape[1])),1)
    v=np.concatenate((qx/np.sqrt(x.shape[1]),g[:,1:]/np.sqrt(g.shape[1])),1)
    def kernel(p):
        return p@u.T if kind=='linear' else np.exp(-cdist(p,u,'sqeuclidean')/2)
    coef=np.linalg.solve(kernel(u)+lam*np.eye(len(u)),target-x*slope)
    return (base+kernel(v)@coef)*model.scale+model.mean


def load(study):
    f=np.load(study+'-panel.npz')
    return f['x'],f['donor'],f['phase'],f['hours'],f['segment']


def split(donors,n):
    u=sorted(set(donors),key=lambda d:hashlib.sha256(('cycle/4/'+d).encode()).hexdigest())
    return [u[j::n] for j in range(n)]


def run(study,development):
    z,groups,phase,t,seg=load(study)
    wx=windows(groups,seg,t)
    assert len(wx)>0
    if development:
        cfg=None
    else:
        cfg=json.loads(Path('lock.json').read_text())
    archives={};scores={};phases={};comparison={}
    for i,hold in enumerate(split(groups,4)):
        tr=np.flatnonzero(~np.isin(groups,hold))
        wt=wx[np.isin(wx[:,0],tr)]
        we=wx[np.isin(groups[wx[:,0]],hold)]
        m=Clock(z,groups,phase,t,seg,tr,wt)
        target=z[we[:,2]]
        assert np.isfinite(target).all()
        preds={}
        keep=m.keep
        def add(key,y):
            preds[key]=y
            per=scores.setdefault(key,{})
            for g in sorted(set(groups[we[:,0]])):
                mask=groups[we[:,0]]==g
                v=(y[mask]-target[mask])**2
                per[g]=[float(v.mean()),float(v[:,keep].mean())]
        if development:
            for v in TAU:
                for k in WARPS:
                    add(f'cycle/{v}/{k}',m.predict(we,v,k))
                add(f'clock/{v}',m.predict(we,v,0,amp=False))
        else:
            v,k=cfg['cycle']
            add('cycle',m.predict(we,v,k))
            add('same amplitude fixed speed',m.predict(we,v,0))
            add('clock',m.predict(we,cfg['clock'],0,amp=False))
            add('uniform amplitude and phase',m.predict(we,v,k,personal=False))
            add('hard phase and amplitude',m.predict(we,v,k,hard=True))
            add('skip first phase',m.predict(we,v,k,skip=True))
            # A wrong phase must come from a different person and the same coarse window.
            src=we[:,0]; swap=[]; same=[]
            for j,a in enumerate(src):
                other=src[(groups[src]!=groups[a])&(m.bin[src]==m.bin[a])&(seg[src]==seg[a])]
                if not len(other):
                    other=src[(groups[src]!=groups[a])&(m.bin[src]==m.bin[a])]
                if len(other):
                    index=sorted(set(other),key=lambda r:hashlib.sha256(f'{a}/{r}'.encode()).hexdigest())[0]
                    swap.append(index);same.append(j)
            if len(same)==len(we):
                add('wrong donor phase',m.predict(we,v,k,swap=np.array(swap)))
            add('harmonic gene retention',direct(m,wt,we,'harmonic',0))
            # A discriminative circular clock reads the same available RNA.
            az=m.z[tr]; bz=m.z[we[:,0]]
            tar=np.stack([np.cos(OMEGA*phase[tr]),np.sin(OMEGA*phase[tr])],axis=1)
            gram=az@az.T/az.shape[1]
            coords=(bz@az.T/az.shape[1])@np.linalg.solve(gram+.4*np.eye(len(gram)),tar)
            center=m.bin[we[:,0]]
            phase_hat=np.arctan2(coords[:,1],coords[:,0])
            diff=np.angle(np.exp(1j*(phase_hat-center)))
            phase_hat=center+np.clip(diff,-6*OMEGA,6*OMEGA)
            dur=t[we[:,2]]-t[we[:,0]]
            before=fourier(phase_hat)@m.coef
            after=fourier(phase_hat+dur*OMEGA)@m.coef
            read=m.intercept+after+np.asarray(m.retain)[(dur>=8).astype(int)]*(bz-before-m.intercept)
            add('discriminative circular clock',read*m.scale+m.mean)
            a,b,c=we.T
            add('carry origin',z[a])
            archives[str(i)+'/windows']=we
            archives[str(i)+'/rhythmic genes']=keep
            phases[str(i)]=dict(held=hold,windows=len(we),matched_wrong_donors=len(same))
        baselines=[('harmonic',0)]+[(kind,lam) for kind in ('linear','rbf') for lam in (.2,2.,12.)]
        for kind,lam in baselines:
            y=direct(m,wt,we,kind,lam)
            add(f'direct/{kind}/{lam}',y)
            if not development and (kind,float(lam))==tuple(cfg['direct']):
                add('direct',y)
        if not development:
            for k,vv in preds.items():
                archives[str(i)+'/'+k]=vv
    avg={k:np.sqrt(np.average(list(v.values()),axis=0)).tolist() for k,v in scores.items()}
    if development:
        winning=lambda prefix:min((v[0],k) for k,v in avg.items() if k.startswith(prefix))[1].split('/')
        c=winning('cycle/'); soft=winning('clock/'); d=winning('direct/')
        config={'cycle':[float(c[1]),float(c[2])],'clock':float(soft[1]),'direct':[d[1],float(d[2])]}
        Path('lock.json').write_text(json.dumps(config,indent=2))
    else:
        np.savez_compressed(study+'-forecast.npz',**archives)
        Path(study+'-forecast.sha256').write_text(hashlib.sha256(Path(study+'-forecast.npz').read_bytes()).hexdigest())
    out={'study':study,'samples':len(z),'donors':len(set(groups)),'genes':z.shape[1],'windows':len(wx),
         'rmse_full_and_rhythmic':avg,'donor_mse':scores,'folds':phases}
    Path(study+'-score.json').write_text(json.dumps(out,indent=2))
    print(study,avg,flush=True)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[1]=='GSE56931' and '--frozen' not in sys.argv)
