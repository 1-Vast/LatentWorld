"""Paired cross-fitted shrinkage of an action contrast at fixed evaluation times."""
from itertools import combinations,permutations,product
import gzip,csv,json,math
from pathlib import Path
import numpy as np
from scipy.io import mmread
from design import simplex,raw_ridge,write
from experiment import OUT,swap_by
from panels import ROOT

def read_daily(day):
    z=np.load(ROOT/'larry.npz');feat=z['x'][:,0];ids=z['clone'];split=z['split'];early=z['count'][:,0]
    with gzip.open(ROOT/'larry-source/metadata.txt.gz','rt') as f:rows=list(csv.DictReader(f,delimiter='\t'))
    mat=mmread(ROOT/'larry-source/clone_matrix.mtx.gz').tocoo()
    assign=np.bincount(mat.col,minlength=len(rows))==1
    taxonomy=sorted({r['Cell type annotation'] for r in rows})
    arms=sorted({r['Cytokine condition'] for r in rows if float(r['Time point'])==day})
    cube=np.zeros((mat.shape[0],len(arms),len(taxonomy)),int)
    for i,j in zip(mat.row,mat.col):
        r=rows[j]
        if assign[j] and float(r['Time point'])==day:cube[i,arms.index(r['Cytokine condition']),taxonomy.index(r['Cell type annotation'])]+=1
    for a,b in combinations(range(len(arms)),2):
        obs=cube[ids][:,[a,b]];mask=(obs.sum(-1).min(1)>0)&(early>0)
        tr=np.flatnonzero(mask&(split=='train'));te=np.flatnonzero(mask&(split=='test'))
        if len(tr)<10 or len(te)<4:continue
        yield '__'.join([arms[a],arms[b]]).replace(' ','_'),(feat,obs,ids,early,tr,te)

def shrink(e,q):
    cross=(e*q).mean(1);power=(q*q).mean()
    se=cross.std(ddof=1)/np.sqrt(len(e))
    return [float(np.clip((cross.mean()-k*se)/max(power,1e-20),0,1)) for k in (0.,1.)]

def exact(y,split,p):
    groups=[np.flatnonzero(split==v) for v in np.unique(split)]
    volume=math.prod(math.factorial(len(g)) for g in groups)
    if volume>50000:return None
    own=np.mean((y-p)**2)
    count=0
    for parts in product(*(permutations(g) for g in groups)):
        ix=np.arange(len(y))
        for g,v in zip(groups,parts):ix[g]=v
        count+=int(np.mean((y-p[ix])**2)<=own+1e-14)
    return dict(configurations=volume,tail=count/volume)

def run(day,name,panel):
    X,c,ids,early,tr,te=panel
    obs=c/np.maximum(c.sum(-1,keepdims=True),1)
    y=obs[:,0]-obs[:,1]
    def contrasts(i,j):
        means=obs[i].mean(0)
        base=np.tile(means[0]-means[1],(len(j),1))
        arm=[simplex(raw_ridge(X[i],obs[i,a],X[j])) for a in [0,1]]
        return base,arm[0]-arm[1]
    oof=[contrasts(tr[tr!=i],[i]) for i in tr]
    btr=np.concatenate([a for a,_ in oof]);dtr=np.concatenate([a for _,a in oof]);lams=shrink(y[tr]-btr,dtr-btr)
    base,direct=contrasts(tr,te); z=y[te]
    methods=dict(common=base,direct=direct,oof=base+lams[0]*(direct-base),conservative=base+lams[1]*(direct-base))
    file=OUT/f'day{day}_{name}.npz'
    np.savez_compressed(file,ids=ids[te],truth=z,counts=c[te],oof_common=btr,oof_direct=dtr,train_y=y[tr],**methods)
    res=dict(train=len(tr),test=len(te),lambdas=lams,score={},swap={},loo_gain={})
    for k,p in methods.items():
        diff=((z-base)**2-(z-p)**2).mean(1)
        res['score'][k]=float(np.mean((z-p)**2)**.5)
        res['swap'][k]=swap_by(p,z,np.minimum(early[te],2))
        res['loo_gain'][k]=np.quantile((diff.sum()-diff)/(len(diff)-1),[0,1]).tolist()
    if name=='G-csf__M-csf' and day==6:
        prim=np.load(OUT/(name+'.npz'));np.testing.assert_allclose(prim['truth'],z,atol=1e-12)
        np.testing.assert_allclose(prim['direct'],direct,atol=1e-12)
        res['exact']={k:exact(z,np.minimum(early[te],2),p) for k,p in [('direct',direct),('interaction',prim['interaction'])]}
    return res
if __name__=='__main__':
    full={}
    for day in [4,6]:
        full[str(day)]={name:run(day,name,panel) for name,panel in read_daily(day)}
    write('paired_risk.json',full)

