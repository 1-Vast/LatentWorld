"""Average over every wrong eligible clone within a test fold; bootstrap independent units."""
from itertools import permutations
from core import *

def summary(v):
    v=np.asarray(v)
    draws=np.random.default_rng(1371).choice(v,(5000,len(v)),replace=True).mean(1)
    return dict(n=len(v),mean=float(v.mean()),wins=int((v<0).sum()),ci=np.percentile(draws,[2.5,97.5]).tolist())

def main():
    panel=np.load(ROOT/'inputs/eval-panel.npz')
    t=np.load(ROOT/'predictions/A-active-tail.npz')
    ids=panel['clone']; fold=folds(ids,5); x=panel['x'];count=panel['count']; outcomes={}
    for label,key in [('predicted','mid'),('measured','real_mid')]:
        ds=[];other=[];own=[]
        for f in range(5):
            idx=np.flatnonzero(np.isin(t['ids'],ids[fold==f]))
            if len(idx)<2:continue
            use=(fold!=f)&(count[:,[1,2,3,4]]>0).all(1)
            w=fit(x[use,1]-x[use,2],x[use,3]-x[use,4],4)
            predicted=pred(w,t[key][idx])
            dist=err(predicted[None,:,:],t['y'][idx,None,:]); same=np.diag(dist)
            wrong=(dist.sum(1)-same)/(len(dist)-1)
            ds.extend(same-wrong);own.extend(same);other.extend(wrong)
        outcomes[label]=dict(own=float(np.mean(own)),other=float(np.mean(other)),difference=summary(ds))
    b=np.load(ROOT/'predictions/B.npz')
    for first,second in [('same_time_reference','direct'),('disjoint_assays','swapped_assays'),('disjoint_assays','common')]:
        outcomes[first+' minus '+second]=summary((err(b[first],b['y'])-err(b[second],b['y'])).mean(1))
    dump('diagnostics',outcomes)
if __name__=='__main__':main()
