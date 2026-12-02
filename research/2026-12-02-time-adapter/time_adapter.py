"""A clock with explicit units, current-state evidence and a carried phase posterior."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.linalg import expm


def interpolate(points, axis, values):
    points = np.clip(points, axis[0], axis[-1])
    left = np.clip(np.searchsorted(axis, points, side="right")-1, 0, len(axis)-2)
    w = ((points-axis[left])/(axis[left+1]-axis[left]))[...,None]
    return values[left]*(1-w)+values[left+1]*w


@dataclass
class Belief:
    position: np.ndarray
    mass: np.ndarray
    state: np.ndarray

    def mean(self):
        return np.einsum("nk,nkg->ng", self.mass, self.state)


class TimeAdapter:
    def __init__(self, positions, curve, scale, temperature, origin, span, unit):
        self.grid, self.curve, self.scale = positions, curve, scale
        self.temperature, self.origin, self.span, self.unit = temperature, origin, span, unit

    @classmethod
    def fit(cls, x, labels, unit, use_unlabelled=True):
        """labels are times or ordinal indices; NaN rows have no time, order or identity."""
        x, labels = np.asarray(x,float), np.asarray(labels,float)
        known = np.isfinite(labels)
        sites = np.unique(labels[known])
        if len(sites)<2:
            raise ValueError("At least two distinct anchors are needed for this clock unit")
        if unit not in {"day","hour","minute","stage"}: raise ValueError("Specify a time unit or stage")
        origin, span = sites[0], sites[-1]-sites[0]
        knots = (sites-origin)/span
        centers = np.stack([x[labels==v].mean(0) for v in sites])
        scale = np.maximum(.05,x[known].std(0))
        grid = np.unique(np.round(np.r_[np.linspace(0,1,61),knots],12))
        base = interpolate(grid,knots,centers)
        curve = base.copy()
        if use_unlabelled and np.any(~known):
            other = x[~known]
            distance = cdist(other/scale,base/scale,"sqeuclidean")/x.shape[1]
            loc = grid[distance.argmin(1)]
            residual = other-interpolate(loc,knots,centers)
            seg = np.clip(np.searchsorted(knots,grid,side="right")-1,0,len(knots)-2)
            width = knots[seg+1]-knots[seg]
            kernel = np.exp(-.5*((grid[:,None]-loc[None,:])/(.22*width[:,None]))**2)
            gate = np.sin(np.pi*(grid-knots[seg])/width)**2
            curve += gate[:,None]*(kernel@residual)/(kernel.sum(1)[:,None]+2)
        err = np.mean(((x[known]-interpolate((labels[known]-origin)/span,grid,curve))/scale)**2,axis=1)
        diameter = np.mean(((centers[-1]-centers[0])/scale)**2)
        temperature = max(.01, .025*diameter, .25*np.median(err))
        return cls(grid,curve,scale,temperature,origin,span,unit)

    def evidence(self,x,positions):
        distances = cdist(x/self.scale,interpolate(positions,self.grid,self.curve)/self.scale,
                          "sqeuclidean") / self.curve.shape[1]
        return -distances/(2*self.temperature)

    def start(self,x,observed=None,window=None,rna=True):
        x=np.asarray(x,float)
        if observed is not None:
            p=np.broadcast_to((np.asarray(observed)-self.origin)/self.span,(len(x),))
            return Belief(p[:,None],np.ones((len(x),1)),x[:,None,:])
        grid=self.grid
        widths=np.diff(np.r_[0,(grid[:-1]+grid[1:])/2,1])
        logmass=np.broadcast_to(np.log(widths),(len(x),len(grid))).copy()
        if rna: logmass+=self.evidence(x,grid)
        if window is not None:
            lo,hi=(np.asarray(v,float).reshape(-1,1) for v in window)
            physical=self.origin+self.span*grid
            logmass=np.where((physical>=lo-1e-9)&(physical<=hi+1e-9),logmass,-np.inf)
            if not np.isfinite(logmass).any(1).all():
                raise ValueError("Observation window has no grid point; use an exact time or refine grid")
        mass=softmax(logmass,axis=1)
        return Belief(np.broadcast_to(grid,mass.shape),mass,np.broadcast_to(x[:,None,:],(*mass.shape,x.shape[1])))

    def advance(self,belief,delta,unit,speed=1.):
        if unit!=self.unit: raise ValueError("Elapsed time must use the calibrated clock unit")
        if not np.isfinite(delta) or delta<0: raise ValueError("Expected a nonnegative duration")
        step=delta/self.span
        p=belief.position
        q=p+step*np.asarray(speed)
        old=interpolate(p,self.grid,self.curve)
        new=interpolate(q,self.grid,self.curve)
        value=new+2.**(-step)*(belief.state-old)
        return Belief(q,belief.mass,value)

    def save(self,path):
        np.savez_compressed(path,grid=self.grid,curve=self.curve,scale=self.scale,temperature=self.temperature,
                            origin=self.origin,span=self.span,unit=self.unit)

    @classmethod
    def load(cls,path):
        with np.load(path) as d:
            return cls(d["grid"],d["curve"],d["scale"],float(d["temperature"]),float(d["origin"]),
                       float(d["span"]),str(d["unit"]))


class RelativeCoordinate:
    """Unoriented snapshot coordinate. A root can set direction, not duration."""
    def __init__(self,x,root=None,direction_pairs=None):
        self.unit="relative"
        self.center=x.mean(0)
        self.scale=np.maximum(.05,x.std(0))
        z=(x-self.center)/self.scale
        axes=np.linalg.svd(z,full_matrices=False)[2][:8]
        self.axis=axes[0].copy()
        if direction_pairs is None:
            if self.axis[np.argmax(abs(self.axis))]<0:self.axis=-self.axis
            if root is not None and np.mean(((root-self.center)/self.scale)@self.axis)>0:self.axis=-self.axis
        else:
            before,after=direction_pairs
            direction=((np.asarray(after)-np.asarray(before))/self.scale)@axes.T
            mean=(direction/np.maximum(1e-12,np.linalg.norm(direction,axis=1,keepdims=True))).mean(0)
            if np.linalg.norm(mean)<1e-8:raise ValueError("Directional evidence does not select a shared direction")
            self.axis=(mean/np.linalg.norm(mean))@axes
        t=z@self.axis
        self.lo,self.hi=np.quantile(t,[.01,.99])
        self.oriented=root is not None or direction_pairs is not None

    def phase(self,x):
        return np.clip((((x-self.center)/self.scale)@self.axis-self.lo)/max(1e-9,self.hi-self.lo),0,1)

    def advance(self,*args,**kwargs):
        raise ValueError("Snapshot coordinate has no calibrated elapsed-time scale")


class ElapsedTransition:
    """Interval-labelled pairs identify a local change per unit without a calendar origin."""
    def __init__(self,pairs,unit):
        source,target,dt=pairs
        source,target,dt=map(lambda a:np.asarray(a,float),(source,target,dt))
        if source.shape!=target.shape or dt.shape!=(len(source),) or np.any(~np.isfinite(dt)) or np.any(dt<=0):
            raise ValueError("Provide matched source, target and strictly positive intervals")
        if unit not in {"day","hour","minute"}:raise ValueError("Specify a physical time unit")
        self.unit=unit
        self.period=float(np.median(dt))
        self.center=source.mean(0)
        flat=np.vstack([source,target])-self.center
        self.axes=np.linalg.svd(flat,full_matrices=False)[2][:min(8,len(source),source.shape[1])].T
        u=((source+target)/2-self.center)@self.axes
        vel=(target-source)@self.axes/(dt/self.period)[:,None]
        uc=u-u.mean(0)
        penalty=.3*max(1e-8,np.sum(uc*uc)/max(1,min(uc.shape)))
        coef=np.linalg.solve(uc.T@uc+penalty*np.eye(uc.shape[1]),uc.T@(vel-vel.mean(0)))
        self.generator=np.zeros((len(coef)+1,len(coef)+1))
        self.generator[:-1,:-1]=coef
        self.generator[-1,:-1]=vel.mean(0)-u.mean(0)@coef

    def advance(self,x,delta,unit):
        if unit!=self.unit or not np.isfinite(delta) or delta<0:raise ValueError("Check duration and units")
        z=(x-self.center)@self.axes
        ext=np.column_stack([z,np.ones(len(z))])
        step=ext@expm(self.generator*delta/self.period)
        return x+(step[:,:-1]-z)@self.axes.T

    def save(self,path):
        np.savez_compressed(path,unit=self.unit,period=self.period,center=self.center,axes=self.axes,generator=self.generator)


def fit_clock(x,dates=None,unit="day",order=None,root=None,use_unlabelled=True,elapsed_pairs=None,direction_pairs=None):
    """Select the strongest supported unit within one comparable protocol."""
    x=np.asarray(x,float)
    def anchored(labels,units):
        if labels is None:return None
        labels=np.asarray(labels,float)
        if labels.shape!=(len(x),):raise ValueError("Provide one label or NaN per snapshot")
        if len(np.unique(labels[np.isfinite(labels)]))>=2:
            return TimeAdapter.fit(x,labels,units,use_unlabelled)
        return None
    physical=anchored(dates,unit)
    if physical is not None:return physical
    if elapsed_pairs is not None:return ElapsedTransition(elapsed_pairs,unit)
    ordinal=anchored(order,"stage")
    if ordinal is not None:return ordinal
    return RelativeCoordinate(x,root=root,direction_pairs=direction_pairs)


def forecast(clock,x,delta=None,unit=None,observed=None,window=None):
    """Common research interface. Origin evidence is expressed in the fitted unit."""
    x=np.asarray(x,float)
    out=dict(unit=clock.unit,future=None)
    if isinstance(clock,RelativeCoordinate):
        return dict(**out,mode="relative",coordinate=clock.phase(x),oriented=clock.oriented,
                    reason="No mapping from this snapshot coordinate to elapsed time")
    physical={"minute":1.,"hour":60.,"day":1440.}
    if delta is not None and unit!=clock.unit:
        if unit not in physical or clock.unit not in physical:
            return dict(**out,mode="unsupported_duration",reason="Elapsed duration requires compatible units")
        delta=delta*physical[unit]/physical[clock.unit]
    if isinstance(clock,ElapsedTransition):
        out.update(mode="elapsed",origin=None)
        if delta is not None:out["future"]=clock.advance(x,delta,clock.unit)
        return out
    start=clock.start(x,observed=observed,window=window)
    out.update(mode="ordinal" if clock.unit=="stage" else "anchored",
               origin=clock.origin+clock.span*(start.mass*start.position).sum(1),belief=start)
    if delta is not None:
        end=clock.advance(start,delta,clock.unit)
        out.update(future=end.mean(),next_belief=end,
                   outside_mass=np.sum(end.mass*((end.position< -1e-10)|(end.position>1+1e-10)),axis=1))
    return out
