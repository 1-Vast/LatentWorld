"""Forecast a measured population change and read its action-sensitive directions.

fit(opening, change, outcomes, changes_by_repeat, train) accepts an arbitrary
opening embedding (RNA or a pretrained latent), a measured within-protocol
change, and measured branch contrasts or action utilities. Missing rows are NaN.
Only the opening embedding is required by predict. Group IDs are never features.
"""
import numpy as np


def valid(a):
    return np.isfinite(a).all(axis=1)


def kernel(rows, queries, scale, kind):
    gram = queries @ rows.T / scale
    if kind == 'linear':
        return gram
    if kind == 'quadratic':
        return gram + .20 * gram**2
    distance = np.maximum((queries**2).sum(1)[:,None]/scale + (rows**2).sum(1)/scale - 2*gram, 0)
    return gram + np.exp(-.5*distance)


class KernelFit:
    def __init__(self, x, y, ridge, kind='linear'):
        self.center=x.mean(0)
        self.rows=x-self.center
        self.scale=max(np.mean((self.rows**2).sum(1)),1e-8)
        self.mean=y.mean(0)
        self.kind=kind
        k=kernel(self.rows,self.rows,self.scale,kind)
        self.weight=np.linalg.solve(k+ridge*np.eye(len(k)),y-self.mean)

    def __call__(self, x):
        return self.mean+kernel(self.rows,x-self.center,self.scale,self.kind)@self.weight


def corr(x,y):
    x=x-x.mean(0)
    y=y-y.mean(0)
    denominator=np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y,axis=0))
    return np.sum(x*y,axis=0)/np.maximum(denominator,1e-9)


def rank01(x):
    if np.ptp(x)<1e-10:
        return np.full(x.shape,.5)
    from scipy.stats import rankdata
    return (rankdata(x)-.5)/len(x)


class Fold:
    def __init__(self, x, m, y, repeats, train):
        train=np.asarray(train)
        self.x,self.m,self.y=x,m,y
        self.xm=train[valid(x[train]) & valid(m[train])]
        self.my=train[valid(m[train]) & valid(y[train])]
        self.xy=train[valid(x[train]) & valid(y[train])]
        if min(len(self.xm),len(self.my),len(self.xy))<2:
            raise ValueError('need two distinct training groups for each measured relation')
        self.mean=y[train[valid(y[train])]].mean(0)
        self.mu=m[self.xm].mean(0)
        # The source baseline is fixed across all variants in a fold and preserved when swapping updates.
        self.origin=KernelFit(x[self.xy],y[self.xy],4)
        self.oo={}
        for kind in ('linear','quadratic','rbf'):
            first=KernelFit(x[self.xm],m[self.xm],1,kind)
            # Honest leave-one-origin-out forecasts for the predictability criterion.
            loo=[]
            for i in self.xm:
                ids=self.xm[self.xm!=i]
                if len(ids)==1:
                    loo.append(m[ids[0]])
                else:
                    loo.append(KernelFit(x[ids],m[ids],1,kind)(x[[i]])[0])
            self.oo[kind]=(first,rank01(corr(np.asarray(loo),m[self.xm])))
        pair=train[valid(repeats[train,0]) & valid(repeats[train,1])]
        self.repeat_groups=len(pair)
        self.reliability=rank01(corr(repeats[pair,0],repeats[pair,1])) if len(pair)>=3 else np.full(m.shape[1],.5)
        self.variance=rank01(m[self.xm].var(0))
        mm=m[self.my]-m[self.my].mean(0)
        yy=y[self.my]-y[self.my].mean(0)
        # The linear teacher's Jacobian in measured coordinates, with training-only ridge.
        gram=mm@mm.T
        lam=max(np.trace(gram)/len(gram),1e-8)
        grad=mm.T@np.linalg.solve(gram+lam*np.eye(len(gram)),yy)
        self.sensitivity=rank01(np.linalg.norm(grad,axis=1)*np.maximum(mm.std(0),1e-3))
        self.direct_order={}
        sx=x[self.xy]-x[self.xy].mean(0)
        dx=x[self.xm]-x[self.xm].mean(0)
        cm=m[self.xm]-m[self.xm].mean(0)
        to_m=rank01(np.linalg.norm(dx.T@cm,axis=1))
        to_y=rank01(np.linalg.norm(sx.T@(y[self.xy]-y[self.xy].mean(0)),axis=1))
        variance=rank01(sx.var(0))
        for family,v in [('variance',variance),('repeat',to_m),('predictable',to_y),
                         ('effect',np.sqrt(to_m*to_y)),('joint',(variance*to_m*to_y)**(1/3))]:
            self.direct_order[family]=np.argsort(-v,kind='stable')

    def base(self,x):
        return self.mean+.2*(self.origin(x)-self.origin.mean)

    def candidate(self,spec):
        fam,rank,reg,kind=spec
        first,fore=self.oo[kind]
        rel=self.reliability
        sens=self.sensitivity
        scores={'variance':self.variance,'repeat':rel,'predictable':fore,'effect':sens,
                'joint':((.05+rel)*(.05+fore)*(.05+sens))**(1/3)}
        ix=np.argsort(-scores[fam],kind='stable')[:min(rank,self.m.shape[1])]
        m=self.m[self.my][:,ix]
        y=self.y[self.my]
        teacher=KernelFit(m,y,reg,kind if fam in ('effect','joint') else 'linear')
        dix=self.direct_order[fam][:min(rank,self.x.shape[1])]
        direct=KernelFit(self.x[self.xy][:,dix],self.y[self.xy],reg,kind)
        return dict(ix=ix,dix=dix,first=first,teacher=teacher,direct=direct)

    def predict(self,fit,opening,update_source=None,measured=None):
        source=opening if update_source is None else update_source
        m=fit['first'](source) if measured is None else measured
        ix=fit['ix']
        ref=fit['teacher'](self.mu[None,ix])
        effect=fit['teacher'](m[:,ix])-ref
        direct=fit['direct'](opening[:,fit['dix']])
        return dict(open=self.base(opening)+effect, direct=direct, change=m, effect=effect)


def specifications():
    for fam in ('variance','repeat','predictable','effect','joint'):
        for rank in (8,16,32,64,96):
            for reg,kind in ((.25,'linear'),(1.,'quadratic'),(4.,'rbf')):
                yield (fam,rank,reg,kind)
