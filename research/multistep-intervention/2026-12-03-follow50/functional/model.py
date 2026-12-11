import itertools,json
import numpy as np
from study import ROOT
B=dict(amp=.30,responsive=.1,teacher=.10,treg=1.,rank=.0,rbf=.10,poly=.03,delta=.8,block=.10,top=.06,up=.03,mono=.04,ashare=.02,tri=.07,hetero=.04,norm=.04,ordinal=.03,support=.06,robust=.04,reg=1.)
EDITS=[('residual amplitude','amp',1.),('first-response gene axes','responsive',.85),('measured-state teacher fraction','teacher',.65),('initial-to-response regularization','treg',.1),('low-rank response denoising','rank',.55),('radial state interaction','rbf',.65),('quadratic modulation','poly',.45),('size of first-specific update','delta',1.5),('within-control-block pairwise fitting','block',.85),('emphasize actions near empirical optimum','top',1.0),('upfront auxiliary functional profiles','up',.35),('single-agent auxiliary functional profiles','mono',.35),('borrow similar action profiles','ashare',.35),('triangulate origin and middle','tri',.50),('action contrast scale','hetero',.65),('normalize state energy','norm',.8),('ordinal pairwise loss target','ordinal',.6),('outside-support attenuation','support',1.2),('robust common response','robust',.8),('functional readout regularization','reg',.15)]
# Direct contenders for state-only knobs keep equal number of effective proposals.
DIRECT={2:('parent differential weighting','xcontrast',.7),3:('parental feature power','power',.55),7:('direct RNA diversity','direct_extra',.85),13:('direct blend with log count proximity','rank_norm',.65)}
class Data:
    def __init__(self):
        q=np.load(ROOT/'panel.npz')
        for k in q.files:setattr(self,k,q[k])
        self.groups=json.loads((ROOT/'groups.json').read_text())
        self.blocks=[[b for b in self.groups if b['g']==g and len(b['a'])>1] for g in range(len(self.x))]
def normalize(s):
    return s/(np.sqrt(np.mean(s*s,axis=1,keepdims=True))+.12)
def geom(d,tr,c,mode,override=None,swap=None):
    tr=np.array(tr,int);known=tr[np.isfinite(d.m[tr,0])]
    if not len(known):raise ValueError('no stage supervision')
    x=d.x;p=d.p;obs=d.m
    avg=(x[tr].mean(0)+p[known].mean(0))/2
    change=obs[known]-p[known]
    std=change.std(0)+.15*np.abs(change.mean(0))
    def rank(v):return np.argsort(np.argsort(v,kind='stable'),kind='stable')/len(v)
    sel=rank(avg)*(1-c['responsive'])+rank(std)*c['responsive']
    ix=np.argsort(-sel,kind='stable')[:512]
    xx=x[:,ix].copy();mu0=xx[tr].mean(0);xx=np.where(np.isfinite(xx),xx,mu0)
    p=p[:,ix];m=obs[:,ix]
    xp=xx+p[known].mean(0)-xx[known].mean(0)
    ch=m[known]-p[known];mean=ch.mean(0);K=xp-xp[known].mean(0)
    A=K@K[known].T;scale=max(A[known].trace()/len(known),1e-7)
    W=np.linalg.solve(A[known]+np.eye(len(known))*scale*c['treg'],ch-mean)
    specific=A@W;mid=xp+mean+c['delta']*specific
    trainmid=mid.copy()
    trainmid[known]=(1-c['teacher'])*mid[known]+c['teacher']*m[known]
    if mode=='direct':
        trainmid=xp.copy();mid=xp.copy()
    if override=='skip': mid=xp+mean
    elif override=='swap': mid=xp+mean+c['delta']*specific[swap]
    elif override=='whole_swap': mid=mid[swap]
    elif override=='restart':mid=np.where(np.isfinite(m),m,mid)
    basis=trainmid[tr]
    def center(a,b):
        return np.clip((a-b.mean(0))/b.std(0).clip(.25),-7,7)
    ts=center(basis,basis); qs=center(mid,basis)
    if mode=='direct':
        v=1+c.get('xcontrast',0.)*(rank(std[ix])-.5)
        def direct_transform(s):
            s=s*v
            a=np.sign(s)*abs(s)**c.get('power',1.)
            f=c.get('direct_extra',0.); r=c.get('rank_norm',0.)
            ranks=np.vstack([rank(row)-.5 for row in a])
            return (1-r)*((1-f)*a+f*np.arcsinh(a))+r*ranks
        ts=direct_transform(ts);qs=direct_transform(qs)
    def kernels(a,b):
        dot=a@b.T/a.shape[1]
        diag=np.mean(a*a,1)[:,None]+np.mean(b*b,1)[None]
        rad=np.exp(-.5*np.maximum(diag-2*dot,0))
        return (1-c['rbf'])*dot+c['rbf']*rad+c['poly']*(np.tanh(dot)**2)
    nt=c['norm']
    ts=(1-nt)*ts+nt*normalize(ts);qs=(1-nt)*qs+nt*normalize(qs)
    ox=center(xp,xp[tr]); ko=ox@ox[tr].T/len(ix)
    k=(1-c['tri'])*kernels(ts,ts)+c['tri']*ko[tr]
    kt=(1-c['tri'])*kernels(qs,ts)+c['tri']*ko
    dist=np.maximum((qs*qs).mean(1)[:,None]+(ts*ts).mean(1)[None]-2*(qs@ts.T)/len(ix),0).min(1)
    weights=dict(ix=ix,basis=basis,K=k,Kq=kt,mu0=mu0,firstW=W,firstmu=mean,source=xp,update=specific,mid=mid)
    return k,kt,dist,weights
def projected(d,g,y0,c):
    n=len(y0);D=np.eye(n)*.12;b=.12*y0.copy()
    for block in d.blocks[g]:
        idx=np.array(block['a']);y=np.asarray(block['y'])
        i,j=np.triu_indices(len(y),1)
        scal=c['top']
        weights=1+scal*((y[i]>=np.quantile(y,.7))|(y[j]>=np.quantile(y,.7)))
        gap=y[i]-y[j];scale=max(.05,np.mean(np.abs(gap)))
        t=(1-c['ordinal'])*gap+c['ordinal']*scale*np.sign(gap)
        E=np.eye(n)[idx[i]]-np.eye(n)[idx[j]]
        D+=E.T@(weights[:,None]*E)/len(i);b+=E.T@(weights*t)/len(i)
    return np.linalg.solve(D,b)
def predict(d,tr,c,mode='open',override=None,swap=None):
    tr=np.array(tr)
    k,kt,dist,w=geom(d,tr,c,mode,override,swap)
    raw=d.seq[tr];fit=(1-c['block'])*raw+c['block']*np.array([projected(d,g,raw[i],c) for i,g in enumerate(tr)])
    base=(1-c['robust'])*fit.mean(0)+c['robust']*np.median(fit,0)
    center=lambda y:y-y.mean(0)
    y=center(fit)
    # Within-background action contrasts remove culture-level sensitivity shifts.
    y-=y.mean(1,keepdims=True)
    for alpha,aux in zip((c['up'],c['mono']),d.aux):
        yy=center(aux[tr]);yy-=yy.mean(1,keepdims=True)
        y=(1-alpha)*y+alpha*yy
    _,_,v=np.linalg.svd(y,full_matrices=False)
    y=(1-c['rank'])*y+c['rank']*(y@v[:1].T)@v[:1]
    ap=d.aux[0,tr];a=ap.T-ap.mean(1)
    diff=((a[:,None]-a[None,:])**2).mean(2);sim=np.exp(-diff/max(np.mean(diff),1e-6))
    y=(1-c['ashare'])*y+c['ashare']*y@(sim/sim.sum(0))
    K=k+c['reg']*np.eye(len(tr))*max(np.trace(k)/len(tr),.05)
    coef=np.linalg.solve(K,y)
    v=raw.std(0);varscale=(v+.02)/(v.mean()+.02)
    adj=(kt@coef)*(1+c['hetero']*(varscale-1))[None]/(1+c['support']*dist[:,None])
    score=base+c['amp']*adj
    return score,{**w,'base':base,'coef':coef,'amp':c['amp'],'dist':dist,'adj':adj}
def measure(y,s):
    i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];dp=s[i]-s[j]
    best=np.isclose(y,y.max(),atol=1e-10,rtol=0);pick=np.isclose(s,s.max(),atol=1e-9,rtol=0)
    ok=abs(dy)>1e-10
    return np.array([float(best[pick].mean()),y.max()-y[pick].mean(),np.mean(np.where(abs(dp[ok])<=1e-9,.5,dp[ok]*dy[ok]>0)) if ok.any() else .5,np.sqrt(np.mean((dp-dy)**2))])
def evaluate(d,pred,g):
    vals=[measure(np.array(b['y']),pred[g,b['a']]) for b in d.blocks[g]]
    return np.mean(vals,0)
def objective(v):return v[1]+.2*v[3]+.04*(1-v[0])
