"""Conditional probability of a scheduled starting stage from current RNA."""
import numpy as np
from scipy.special import softmax


DEFAULT = dict(group_balance=False, median=False, within=0., signal=False, top=False,
               whiten=0., clip=False, absolute=False, local=0., cosine=0., hetero=0.,
               temperature=1., uniform=0., calibrate=False, ensemble=0., offset=False)
PROPOSALS = [
    ("balance_groups", {"group_balance": True}), ("median_reference", {"median": True}),
    ("noise_scale", {"within": .5}), ("within_scale", {"within": 1.}),
    ("weight_phase_signal", {"signal": True}), ("half_panel", {"top": True}),
    ("shrink_covariance", {"whiten": .35}), ("strong_covariance", {"whiten": .75}),
    ("bounded_distance", {"clip": True}), ("absolute_distance", {"absolute": True}),
    ("nearest_observations", {"local": .25}), ("more_local", {"local": .65}),
    ("direction_evidence", {"cosine": .25}), ("phase_variance", {"hetero": .35}),
    ("sharper", {"temperature": .55}), ("softer", {"temperature": 1.8}),
    ("prior_floor", {"uniform": .06}), ("group_calibration", {"calibrate": True}),
    ("reference_ensemble", {"ensemble": .35}), ("offset_invariance", {"offset": True})]


class Clock:
    def __init__(self, training, groups, cfg):
        self.cfg = cfg
        self.calibration = 1.
        x = np.asarray(training,float)
        group_center = np.stack([x[groups==g].mean(0) for g in np.unique(groups)])
        reference = group_center if cfg["group_balance"] else x
        centers = np.median(reference,axis=0) if cfg["median"] else reference.mean(0)
        total = x.reshape(-1,x.shape[-1]).std(0)
        residual = x-centers
        noise = residual.reshape(-1,x.shape[-1]).std(0)
        self.scale = np.maximum(.05,np.sqrt((1-cfg["within"])*total**2+cfg["within"]*noise**2))
        signal = np.mean((centers-centers.mean(0))**2,axis=0)/np.maximum(.0025,noise**2)
        weight = np.sqrt(.1+signal) if cfg["signal"] else np.ones(len(signal))
        if cfg["top"]:
            weight[np.argsort(signal)[:len(signal)//2]]=0.
        self.factor = np.sqrt(weight/weight.mean())/self.scale
        self.whitening = None
        if cfg["whiten"]:
            z = residual.reshape(-1,x.shape[-1])*self.factor
            cov = np.cov(z.T)
            values,vectors = np.linalg.eigh((1-cfg["whiten"])*np.eye(len(signal))+cfg["whiten"]*cov)
            self.whitening=(vectors/np.sqrt(values.clip(min=.05)))@vectors.T
        self.centers = self.transform(centers)
        self.examples = self.transform(x)
        self.group_center = self.transform(group_center)
        err = np.mean((self.examples-self.centers)**2,axis=-1)
        diameter = np.mean((self.centers[-1]-self.centers[0])**2)
        self.temp=max(.01,.025*diameter,.25*np.median(err))*cfg["temperature"]
        self.stage_var = np.maximum(.03,np.mean((self.examples-self.centers)**2,axis=0))
        self.stage_var /= self.stage_var.mean(0)

    def transform(self,x):
        z=np.asarray(x,float)*self.factor
        return z if self.whitening is None else z@self.whitening

    def distance(self,x,center):
        diff=x[:,None]-center
        if self.cfg["offset"]:
            diff=diff-np.median(diff,axis=-1,keepdims=True)
        if self.cfg["clip"]:
            diff=np.clip(diff,-2,2)
        return np.mean(abs(diff) if self.cfg["absolute"] else diff**2,axis=-1)

    def posterior(self,x,stages,temperature=None):
        cfg=self.cfg
        q=self.transform(x)
        center=self.centers[stages]
        dist=self.distance(q,center)
        if cfg["local"]:
            local=[]
            for s in stages:
                d=self.distance(q,self.examples[:,s])
                k=min(3,d.shape[1])
                local.append(np.partition(d,k-1,axis=1)[:,:k].mean(1))
            dist=(1-cfg["local"])*dist+cfg["local"]*np.stack(local,axis=1)
        if cfg["cosine"]:
            dot=q@center.T
            norms=np.linalg.norm(q,axis=1)[:,None]*np.linalg.norm(center,axis=1)
            dist=(1-cfg["cosine"])*dist+cfg["cosine"]*(1-dot/norms.clip(min=1e-12))
        if cfg["hetero"]:
            v=self.stage_var[stages]
            d=((q[:,None]-center)**2/v+np.log(v)).mean(-1)
            dist=(1-cfg["hetero"])*dist+cfg["hetero"]*d
        denom=2*self.temp*(self.calibration if temperature is None else temperature)
        p=softmax(-dist/denom,axis=1)
        if cfg["ensemble"]:
            members=[softmax(-self.distance(q,c[stages])/denom,axis=1) for c in self.group_center]
            p=(1-cfg["ensemble"])*p+cfg["ensemble"]*np.mean(members,axis=0)
        return (1-cfg["uniform"])*p+cfg["uniform"]/len(stages)


def fit_clock(x,groups,cfg):
    c=Clock(x,groups,cfg)
    labels=np.unique(groups)
    if cfg["calibrate"] and len(labels)>1:
        temps=(.4,.7,1.,1.5,2.5)
        scores=np.zeros(len(temps))
        for g in labels:
            m=Clock(x[groups!=g],groups[groups!=g],cfg)
            stages=np.arange(x.shape[1]-1)
            held=x[groups==g][:,stages].reshape(-1,x.shape[2])
            target=np.tile(stages,(groups==g).sum())
            for k,t in enumerate(temps):
                prob=m.posterior(held,stages,temperature=t)
                scores[k]+=-np.log(prob[np.arange(len(held)),target].clip(min=1e-12)).mean()
        c.calibration=temps[int(scores.argmin())]
    return c
