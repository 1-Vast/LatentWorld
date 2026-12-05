"""Conservative three-way spectral overlap, including explicit missing evidence."""
from types import SimpleNamespace
import numpy as np
from estimator import Study,center_groups


MARGINAL=(.10,.20,.02)
OVERLAP=.75


def symmetric(x):
    return (x+x.T)/2


def whiten(x):
    val,q=np.linalg.eigh(symmetric(x.T@x/len(x)))
    scale=max(np.trace(x.T@x/len(x))/x.shape[1],1e-10)
    return (q/np.sqrt(np.maximum(val,0)+.025*scale))@q.T


def sufficient_overlap(operators,thresholds=MARGINAL,overlap=OVERLAP):
    if not operators or len(operators)!=len(thresholds) or not 0<overlap<=1:
        raise ValueError("Supply one cutoff per operator and minimum coverage in (0,1].")
    n=next((o.shape[0] for o in operators if o is not None),0)
    if any(o.shape!=(n,n) for o in operators if o is not None):
        raise ValueError("Evidence operators must share the same state coordinates.")
    eye=np.eye(n)
    missing=sum(o is None for o in operators)
    if missing:
        return np.zeros((n,0)),dict(status="unknown",missing=int(missing))
    e=np.zeros((n,n))
    projectors=[]
    spectra=[]
    for matrix,t in zip(operators,thresholds):
        vals,v=np.linalg.eigh(symmetric(matrix))
        high=v[:,vals>=t]
        proj=high@high.T
        e+=eye-proj
        projectors.append(proj)
        spectra.append(vals.tolist())
    val,q=np.linalg.eigh(symmetric(e))
    keep=q[:,val<=1-overlap+1e-12]
    lower=[float(np.linalg.eigvalsh(symmetric(keep.T@proj@keep)).min()) for proj in projectors] if keep.shape[1] else []
    assert not lower or min(lower)>=overlap-1e-10
    return keep,dict(status="qualified" if keep.shape[1] else "measured_below_threshold",
        rank=keep.shape[1],error_eigenvalues=val.tolist(),minimum_coverage=lower,marginal_spectra=spectra)


class ConjunctiveStudy(Study):
    def __init__(self,p,measured_only=False,level="source_unit"):
        super().__init__(p)
        self.measured_only=measured_only
        self.level=level

    def projection(self,c,i,raw,forecast,baseline):
        p=self.p
        width=raw.shape[1]
        if not hasattr(p,"matched_unit") and self.level!="plate_window":
            info=dict(status="unknown",rank=0,missing=["independent midpoint measurements resolving the target well",
                "linked parallel branches resolving differences among those sources"])
            basis=np.zeros((width,1))
        else:
            units=np.unique(p.g[i] if self.level=="plate_window" else p.matched_unit[i])
            measures=[];guesses=[];effects=[];groups=[]
            if self.level=="plate_window":
                baseline=baseline.copy()
                for batch in np.unique(p.batch[i]):
                    left=i[p.batch[i]!=batch]
                    out=i[p.batch[i]==batch]
                    baseline[out]=self.common(tuple(left))[out]
            for unit in units:
                r=i[(p.g[i] if self.level=="plate_window" else p.matched_unit[i])==unit]
                rep=p.half if self.level=="plate_window" else p.repeat_index
                first=r[rep[r]==0]; second=r[rep[r]==1]
                assert set(p.a[first])==set(p.a[second])=={0,1}
                measures.append([raw[first].mean(0),raw[second].mean(0)])
                guesses.append(forecast[r].mean(0))
                contrast=p.y[r[p.a[r]==1]].mean()-p.y[r[p.a[r]==0]].mean()
                if self.level=="plate_window":
                    # Remove the training-estimated common two-action contrast.
                    contrast-=float((baseline[r,1]-baseline[r,0]).mean())
                effects.append(contrast)
                groups.append("after_condition_reference" if self.level=="plate_window" else p.g[r[0]])
            g=np.array(groups)
            measures=np.array(measures)
            x,y=(center_groups(measures[:,k],g) for k in (0,1))
            mid=(x+y)/2
            W=whiten(mid)
            target=mid@W
            pred=center_groups(np.array(guesses),g)@W
            n=len(g)
            # Training-time estimates can be negative. Only sufficiently positive
            # eigenvalues have eligibility. No absolute value is taken.
            P=symmetric((target.T@target-(target-pred).T@(target-pred))/n)
            R=symmetric((x@W).T@(y@W)/n)
            d=center_groups(np.array(effects)[:,None],g)
            cross=target.T@d/n
            A=cross@cross.T/max(float(np.mean(d**2)),1e-10)
            if self.measured_only:
                keep,info=sufficient_overlap([R,A],MARGINAL[1:])
            else:
                keep,info=sufficient_overlap([P,R,A])
            info["source_groups"]=len(units)
            basis=W@keep if keep.shape[1] else np.zeros((width,1))
        self.info=info
        return SimpleNamespace(std=np.ones(width),basis=basis,predict=None,repeat=None,sensitivity=None)
