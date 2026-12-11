"""Train-only local regressions of replicate-supported treatment contrasts."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


@dataclass
class Panel:
    name: str
    ids: np.ndarray
    stage: np.ndarray
    start: np.ndarray
    mid: np.ndarray
    y: np.ndarray
    rep: np.ndarray | None
    actions: list


def catalog():
    # Interleave supervision, bandwidth, and amplitude so an early incumbent can be replaced.
    for i in range(150):
        j = i % 50
        yield {"rule": j % 5, "band": [.22, .55, 1.1, 2.4, 5.][(j // 5 + j % 5) % 5],
               "shrink": [.55, 1.][j // 25] / (1 + i // 50 * .3), "serial": i+1}


def splits(d):
    for left, right in combinations(np.unique(d.ids), 2):
        train = np.flatnonzero((d.ids != left) & (d.ids != right))
        test = np.flatnonzero((d.ids == left) | (d.ids == right))
        pairs = [(i,j) for i in test for j in test
                 if d.ids[i] != d.ids[j] and d.stage[i] == d.stage[j] and d.stage[i] in d.stage[train]]
        if pairs:
            i, j = np.array(pairs).T
            yield train, i, j


def stage_reference(array, stages, train_stages):
    return np.stack([array[train_stages == s].mean(0) if s in train_stages else array.mean(0) for s in stages])


def distances(z, query):
    scale = max(float(np.mean(np.var(z,axis=0))), 1e-8)
    return ((query[:,None]-z[None])**2).mean(2) / scale


class Fit:
    def __init__(self, d, tr):
        self.tr = tr
        self.stages = d.stage[tr]
        self.y = d.y[tr]
        self.ref = stage_reference(self.y,self.stages,self.stages)
        self.scale = max(np.sqrt(np.mean(center(self.y)**2)),1e-8)
        self.a, self.b = np.triu_indices(self.y.shape[1],1)
        self.pairs = np.eye(self.y.shape[1])[self.a] - np.eye(self.y.shape[1])[self.b]
        # Use only measured training rows. The origin-only comparator selects its own features.
        self.feat = {}
        x,m = d.start[tr],d.mid[tr]
        for key,score in (("origin",np.var(x,0)),("measured",np.var(x,0)+np.var(m-x,0)+np.var(m,0))):
            cols = np.argsort(-score,kind="stable")[:128]
            rows = x[:,cols] if key=="origin" else np.concatenate((x[:,cols],m[:,cols]))
            sd=np.maximum(rows.std(0),.15)
            self.feat[key]=(cols,sd,x[:,cols]/sd,(m[:,cols]-x[:,cols])/sd)
        contrast=(self.y-self.ref)@self.pairs.T / self.scale
        topgap=(self.y.max(1,keepdims=True)-self.y) / self.scale
        proximity=np.exp(-.7*np.minimum(topgap[:,self.a],topgap[:,self.b]))
        if d.rep is None:
            agreement=np.ones_like(contrast)
        else:
            rep=d.rep[tr] - self.ref[:,:,None]
            pairs=rep[:,self.a,:]-rep[:,self.b,:]
            counts=np.isfinite(pairs).sum(2)
            agreement=np.divide(np.abs(np.nansum(np.sign(pairs),axis=2)),counts,
                                out=np.zeros_like(contrast),where=counts>0)
        ones=np.ones_like(contrast)
        self.supervision=[
            (contrast,ones),(np.clip(contrast,-1.25,1.25),ones),
            (contrast,.2+.8*proximity),(contrast,.15+.85*agreement**2),
            (.6*contrast+.4*np.tanh(contrast)*agreement,.15+.85*proximity*agreement)]

    def predict(self, start, mid, stages, spec, lane):
        rule=spec["rule"]
        ref=stage_reference(self.y,stages,self.stages)
        cols,sd,train_x,train_r=self.feat["origin" if lane=="origin" else "measured"]
        x=start[:,cols]/sd
        r=(mid[:,cols]-start[:,cols])/sd if lane!="origin" else None
        stage=np.equal(stages[:,None],self.stages[None,:])
        if lane=="readout":
            fraction=[.25,.55,.10,.40,.15][rule]
            dis=(fraction*distances(train_x,x)+(1-fraction)*distances(train_r,r))
            lgt=-.5*dis/spec["band"]+np.log(np.where(stage,1.,.18))
            weights=np.exp(lgt-lgt.max(1,keepdims=True))
            weights/=weights.sum(1,keepdims=True)
            target,reliability=self.supervision[rule]
            coeff=weights@reliability
            rhs=(weights@(reliability*target))@self.pairs
            k=self.y.shape[1]
            mat=(self.pairs.T[None]*coeff[:,None,:])@self.pairs
            # Regularize only the inferred update, preserving the common functional response.
            mat+=np.eye(k)[None]*(k*.05)
            corr=np.linalg.solve(mat,rhs[:,:,None])[:,:,0]
            return ref+spec["shrink"]*self.scale*corr
        inputs=train_x if lane=="origin" else np.column_stack((train_x,train_r))
        query=x if lane=="origin" else np.column_stack((x,r))
        mu=inputs.mean(0)
        z, zq=inputs-mu,query-mu
        var=max(np.mean(z**2),.01)
        lin=z@z.T/(z.shape[1]*var)
        lin_q=zq@z.T/(z.shape[1]*var)
        gram=np.exp(-.5*distances(inputs,inputs)/spec["band"])
        cross=np.exp(-.5*distances(inputs,query)/spec["band"])
        if rule in (0,2):
            gram,cross=lin,lin_q
        elif rule==4:
            gram=(lin+gram)/2
            cross=(lin_q+cross)/2
        ss=np.equal(self.stages[:,None],self.stages[None,:])
        gram=gram+.8*ss+1.
        cross=cross+.8*stage+1.
        reg=(.025*spec["band"] if rule in (0,1,4) else .15*spec["band"])
        rhs=center(self.y-self.ref) if rule in (0,1,4) else center(self.y)
        pred=cross@np.linalg.solve(gram+np.eye(len(gram))*reg,rhs)
        corr=pred if rule in (0,1,4) else pred-center(ref)
        return ref+spec["shrink"]*corr


def tie_mask(x):
    picks=np.isclose(x,x.max(axis=-1,keepdims=True),atol=1e-10,rtol=0)
    return picks/picks.sum(axis=-1,keepdims=True)


def regret(y, p):
    return y.max(axis=-1)-(y*tie_mask(p)).sum(axis=-1)


def by_origin(values,ids, stages):
    labels=np.unique(ids)
    return np.array([np.mean([values[(ids==g)&(stages==s)].mean() for s in np.unique(stages[ids==g])])
                     for g in labels])


def detail(y,p):
    # For all unordered pairs, mean squared contrast error is 2K/(K-1) times centered MSE.
    a,b=np.triu_indices(y.shape[1],1)
    yp=y[:,a]-y[:,b]
    pp=p[:,a]-p[:,b]
    accuracy=(np.sign(yp)*np.sign(pp)+1)/2
    return dict(regret=regret(y,p), pair_rmse=np.sqrt(((yp-pp)**2).mean(1)),
                pair_direction=accuracy.mean(1), top_hit=(tie_mask(y)>0).__mul__(tie_mask(p)).sum(1))
