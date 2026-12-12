"""Train-only direct RNA and fate baselines, with a fixed ridge state probe."""
import json
from pathlib import Path

import numpy as np


PENALTIES = (.0001,.001,.01,.1,1.)
WIDTHS = (.5,1.,2.)
LANDMARKS = 128
PROBE_PENALTY = .01


def _array(x,shape,finite=True):
    a = np.asarray(x,dtype=np.float64)
    if a.ndim!=len(shape) or any(d is not None and a.shape[j]!=d for j,d in enumerate(shape)):
        raise ValueError(f'expected shape {shape}, received {a.shape}')
    if finite and not np.isfinite(a).all():
        raise ValueError('nonfinite input')
    return a


def _train(train):
    x = _array(train['x'],(None,128))
    if not len(x):
        raise ValueError('training origins are required')
    y = _array(train['y'],(len(x),2,256),finite=False)
    n = _array(train['n'],(len(x),2))
    c = _array(train['counts'],(len(x),3))
    if (n<0).any() or (c<0).any() or not np.isfinite(y[n>0]).all():
        raise ValueError('invalid counts or RNA in an observed training row')
    return x,y,n,c


def _standardize(x,test):
    m = x.mean(0)
    s = x.std(0)
    s = np.maximum(s,np.maximum(1.e-8,.01*np.sqrt(np.mean(s**2))))
    return (x-m)/s,(test-m)/s


def _distances(x,y):
    return np.maximum(np.sum(x*x,1)[:,None]+np.sum(y*y,1)-2*x@y.T,0.)


def _rbf(x,test):
    # Exact kernel span up to LANDMARKS, bounded feature solves above it.
    rng = np.random.default_rng(1959)
    bank = x if len(x)<=LANDMARKS else x[np.sort(rng.choice(len(x),LANDMARKS,replace=False))]
    gram = _distances(bank,bank)
    positive = gram[np.triu_indices(len(bank),1)]
    positive = positive[positive>1.e-12]
    median = float(np.median(positive)) if len(positive) else 1.
    d,dt = _distances(x,bank),_distances(test,bank)
    for width in WIDTHS:
        scale = .5/(median*width**2)
        eigen,basis = np.linalg.eigh(np.exp(-scale*gram))
        keep = eigen>eigen[-1]*1.e-10
        invroot = basis[:,keep]/np.sqrt(eigen[keep])
        yield np.exp(-scale*d)@invroot,np.exp(-scale*dt)@invroot


def _prob(p):
    a = np.maximum(np.asarray(p,dtype=np.float64),0.)
    a /= np.maximum(a.max(1,keepdims=True),1.e-8)
    a = np.maximum(a,1.e-8)
    return a/a.sum(1,keepdims=True)


def _ridge(x,query,y,penalties,probability=False):
    """Exact LOO for a linear smoother with fixed outer preprocessing.

    The intercept is free. LOO holds the full-fit n*penalty and feature basis
    fixed and removes each measured training target once. Standardization,
    landmark placement and lengths use only outer training origins.
    """
    center = y.mean(0)
    if len(y)==1:
        return 0.,np.broadcast_to(center,(len(query),y.shape[1])).copy()
    x0 = x.mean(0)
    xc = x-x0
    eigen,basis = np.linalg.eigh(xc.T@xc)
    eigen = np.maximum(eigen,0.)
    u = xc@basis
    xy = u.T@(y-center)
    if len(penalties)>1:
        y_var = y.var(0)
        scale = np.sqrt(np.maximum(y_var,max(1.e-12,.01*y_var.mean())))
        squares = u*u
        scores = []
        for lam in penalties:
            shrink = 1/(eigen+len(y)*lam)
            coef = xy*shrink[:,None]
            errors = (y-center-u@coef)/(1.-1/len(y)-squares@shrink)[:,None]
            scores.append(float(-np.mean(np.sum(y*np.log(_prob(y-errors)),axis=1)))
                          if probability else float(np.mean((errors/scale)**2)))
        chosen = int(np.argmin(scores))
        loss = scores[chosen]
    else:
        chosen,loss = 0,0.
    coef = xy/(eigen+len(y)*penalties[chosen])[:,None]
    return loss,center+((query-x0)@basis)@coef


def _targets(x,y,n,c,test):
    mean = np.empty((2,256))
    drift = np.zeros((2,128))
    for j in range(2):
        take = n[:,j]>0
        if take.any():
            mean[j] = y[take,j].mean(0)
            drift[j] = (y[take,j,:128]-x[take]).mean(0)
        else:
            mean[j] = np.r_[x.mean(0),np.zeros(128)]
    measured = c.sum(1)>0
    freq = c[measured]/c[measured].sum(1,keepdims=True)
    p = (freq.sum(0)+.5)/(len(freq)+1.5)
    common = dict(y=np.broadcast_to(mean,(len(test),2,256)).copy(),
                  p=np.broadcast_to(p,(len(test),3)).copy())
    return common,drift,measured,freq


def _fitted(designs,y,n,measured,freq,common,penalties):
    output = {k:v.copy() for k,v in common.items()}
    best = np.full(3,np.inf)
    for x,q in designs:
        for j in range(2):
            take = n[:,j]>0
            if take.any():
                loss,p = _ridge(x[take],q,y[take,j],penalties)
                if loss<best[j]:
                    output['y'][:,j],best[j] = p,loss
        if measured.any():
            loss,p = _ridge(x[measured],q,freq,penalties,probability=True)
            if loss<best[2]:
                output['p'],best[2] = _prob(p),loss
    return output


def predict(train,query):
    """Read only the origin x from the query and predict both RNA and fate."""
    x,y,n,c = _train(train)
    q = _array(query['x'],(None,128))
    common,shift,measured,freq = _targets(x,y,n,c,q)
    drift = {k:v.copy() for k,v in common.items()}
    drift['y'][:,:,:128] = q[:,None]+shift
    a,b = _standardize(x,q)
    return dict(mean=common,drift=drift,
                ridge=_fitted([(a,b)],y,n,measured,freq,common,PENALTIES),
                rbf=_fitted(_rbf(a,b),y,n,measured,freq,common,PENALTIES))


def probe(train,features,test_features):
    """Read only the supplied frozen state with a fixed standardized ridge."""
    x,y,n,c = _train(train)
    a = _array(features,(len(x),None))
    if not a.shape[1]:
        raise ValueError('probe requires at least one state coordinate')
    b = _array(test_features,(None,a.shape[1]))
    common,_,measured,freq = _targets(x,y,n,c,b)
    return _fitted([_standardize(a,b)],y,n,measured,freq,common,(PROBE_PENALTY,))


def check():
    rng = np.random.default_rng(601)
    x = rng.normal(size=(9,128))
    labels = np.stack((np.c_[x+1,x*2],np.c_[x-2,x*3]),axis=1)
    n = np.ones((len(x),2))
    n[0,0] = 0
    labels[0,0] = np.nan
    fate = np.eye(3)[np.arange(len(x))%3].astype(int)
    fate[:2] = 0
    train = dict(x=x,y=labels,n=n,counts=fate)
    query = dict(x=x[:3])
    methods = predict(train,query)
    for values in (*methods.values(),probe(train,x[:,:3],x[:3,:3])):
        assert values['y'].shape==(3,2,256) and np.isfinite(values['y']).all()
        p = values['p']
        assert p.shape==(3,3) and p.dtype==np.float64 and ((p>0)&(p<1)).all()
        np.testing.assert_allclose(p.sum(1),1.,atol=2.e-15,rtol=0.)
    np.testing.assert_allclose(methods['drift']['y'][:,0,:128],x[:3]+1)
    poisoned = labels.copy()
    poisoned[0,0] = 1.e6
    for k,values in predict(dict(train,y=poisoned),dict(query,counts=-1)).items():
        for field,value in values.items():
            np.testing.assert_array_equal(value,methods[k][field])
    single = predict({k:v[:1] for k,v in train.items()},query)
    np.testing.assert_allclose(single['rbf']['p'],1/3)
    assert np.isfinite(single['ridge']['y']).all()
    design,target = x[:6,:3],x[:6,3:6]
    penalties = (.003,.01,.1)
    loss,pred = _ridge(design,design,target,penalties)
    scale = np.sqrt(np.maximum(target.var(0),max(1.e-12,.01*target.var(0).mean())))
    explicit = []
    for lam in penalties:
        diff = [target[j]-_ridge(design[np.arange(6)!=j],design[j:j+1],
                                 target[np.arange(6)!=j],(6/5*lam,))[1][0] for j in range(6)]
        explicit.append(float(np.mean((diff/scale)**2)))
    np.testing.assert_allclose(loss,min(explicit),atol=1.e-12,rtol=1.e-12)
    reference = _ridge(design,design,target,(penalties[int(np.argmin(explicit))],))[1]
    np.testing.assert_allclose(pred,reference,atol=1.e-12,rtol=1.e-12)
    return dict(methods=sorted(methods),max_loo_error=float(abs(loss-min(explicit))),
                positive_probability=True,masked_poison_equal=True,single_train_row=True)


if __name__=='__main__':
    Path('evidence/direction_baselines_check.json').write_text(
        json.dumps(check(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
