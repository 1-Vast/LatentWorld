"""Does source-window ATAC add information after RNA composition on four actual donor histories?"""
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist, pdist
from scipy.special import softmax

ROOT=Path(__file__).resolve().parent


def predict(data,i,j,tr,te):
    x,atac=data["x"],data["a"]
    pool=x[tr,i].reshape(-1,x.shape[-1])
    avg=pool.mean(0)
    order=np.argsort(-avg,kind="stable")[:1024]
    sel=order[np.argsort(-pool[:,order].var(0),kind="stable")[:128]]
    xx=x[:,i][:,:,sel].astype(float)
    source=xx.mean(1)
    end=x[:,j][:,:,sel].astype(float).mean(1)
    train=xx[tr].reshape(-1,128);mu=train.mean(0);std=np.maximum(.1,train.std(0))
    pc=np.linalg.svd((train-mu)/std,full_matrices=False)[2][:6].T
    z=(xx-mu)/std@pc
    centers,_=kmeans2(z[tr].reshape(-1,6),5,minit="++",seed=41,iter=35)
    d=cdist(z.reshape(-1,6),centers,"sqeuclidean").reshape(len(source),-1,len(centers))
    temperature=max(.1,np.median(d[tr].min(2)))
    hist=softmax(-d/temperature,axis=2).mean(1)
    a=atac[:,i].mean(1).astype(float)
    def distances(a):
        scale=max(1e-9,np.median(pdist(a[tr],"sqeuclidean")))
        return cdist(a,a[tr],"sqeuclidean")/scale
    dist,comp,chrom=(distances(k) for k in (source,hist,a))
    delta=end[tr]-source[tr]
    def act(bias):
        return source[te]+softmax(-bias,axis=1)@delta
    out=dict(persist=source[te], stage=np.broadcast_to(end[tr].mean(0),end[te].shape),
             mean=act(dist[te]), composition=act((dist+.25*comp)[te]),
             atac=act((dist+.25*comp+.25*chrom)[te]))
    # Average risks across all three alternative donor measurements, not their predictions.
    for k in range(1,4):
        out[f"wrong{k}"]=act((dist+.25*comp)[te]+.25*chrom[(te+k)%4])
    return out,end[te],sel


def main():
    data=np.load(ROOT/"multiome.npz")
    out={};saved={}
    for i,j in ((0,1),(1,2),(0,2)):
        tag=f"{i}{j}"; m=[]
        for u in range(4):
            tr=np.array([v for v in range(4) if v!=u]);te=np.array([u])
            p,y,sel=predict(data,i,j,tr,te)
            saved[f"{tag}_{u}_truth"]=y
            saved[f"{tag}_{u}_sel"]=sel
            for k,val in p.items():saved[f"{tag}_{u}_p_{k}"]=val
            m.append({k:float(np.sqrt(np.mean((val-y)**2))) for k,val in p.items()})
        # Choose the nearest two origins on all shared genes without looking at future RNA.
        group=data["x"][:,i].mean(1)
        pairs=list(itertools.combinations(range(4),2))
        nearest=min(pairs,key=lambda ab:np.linalg.norm(group[ab[0]]-group[ab[1]]))
        te=np.array(nearest); tr=np.array([v for v in range(4) if v not in te])
        p,y,sel=predict(data,i,j,tr,te)
        scores={};saved[tag+"_pair_truth"]=y
        saved[tag+"_pair_sel"]=sel
        for k,val in p.items():
            saved[tag+"_pair_p_"+k]=val
            scores[k]=float(np.sqrt(np.mean(((val[0]-val[1])-(y[0]-y[1]))**2)))
        out[tag]=dict(loo=m,nearest=list(map(int,te)),pair=scores,
                      zero_diff=float(np.sqrt(np.mean((y[0]-y[1])**2))))
    (ROOT/"multiome-test.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"multiome-pred.npz",**saved)
    print("independent source ATAC", {t:{k:float(np.mean([d[k] for d in s["loo"]])) for k in ("mean","composition","atac")} for t,s in out.items()})


if __name__=="__main__":main()
