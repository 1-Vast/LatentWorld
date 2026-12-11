"""Exploratory, train-only admission of an extra baseline measurement at fixed model weights."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.special import softmax
from belief import Axis,Belief,error
from confirm import groups_for
from prepare import assay_matrix
from sensitivity import h5counts,aggregate,lsi

def compare(z,ids,tr,te,build,lock,name):
    y=z["y"];x=z["x"]
    def pred(fit,query):
        extra=build(fit)
        sources=[{"rna":x},{"rna":x,"extra":extra}]
        forecasts=[]
        for blocks in sources:
            m=Belief({k:v[fit] for k,v in blocks.items()},y[fit])
            weights=m.weights({k:v[query] for k,v in blocks.items()},len(query),lock["accepted"])
            forecasts.append(weights@m.y)
        return forecasts
    folds=groups_for(np.full(len(tr),"one"),ids[tr])
    gain=np.empty(len(tr))
    for f in np.unique(folds):
        query=tr[folds==f]
        first,both=pred(tr[folds!=f],query)
        gain[folds==f]=error(first,y[query])-error(both,y[query])
    se=gain.std(ddof=1)/np.sqrt(len(tr));combine=gain.mean()>se
    first,both=pred(tr,te);observed=y[te]
    before,after=error(first,observed),error(both,observed)
    np.savez_compressed("results/view_"+name+".npz",ids=ids[te],y=observed,rna=first,joint=both,inner_gain=gain)
    return dict(train=len(tr),test=len(te),inner_mse_gain=float(gain.mean()),inner_se=float(se),
                retained=bool(combine),rna=float(np.sqrt(before.mean())),joint=float(np.sqrt(after.mean())),
                selected=float(np.sqrt((after if combine else before).mean())))
def main():
    lock=json.loads(Path("lock.json").read_text());z=np.load("panels/CellTag.npz");ids=z["group"]
    with open("raw/clone_map.csv") as f:rows=list(csv.DictReader(f))
    bc,cell=assay_matrix("rna");cell=cell[:,z["rna_index"]].toarray()
    early={r["cell.bc"].split("-rna-")[1]:r["clone.id"] for r in rows if r["assay"]=="rna" and r["day"]=="d2"}
    key={k:i for i,k in enumerate(ids)};mapping=np.array([key.get(early.get(b),-1) for b in bc])
    def composition(fit):
        use=np.isin(mapping,fit)
        axis=Axis(cell[use],np.ones(sum(use))/sum(use))
        scores=axis.linear(cell)@axis.basis[:,:6]
        cent,_=kmeans2(scores[use],4,minit="++",seed=413,iter=30)
        d=cdist(scores,cent,"sqeuclidean"); temp=max(np.median(d[use].min(1)),1.e-8)
        probs=softmax(-d/temp,axis=1);acc=np.zeros((len(ids),4))
        ok=mapping>=0;np.add.at(acc,mapping[ok],probs[ok])
        return acc/np.maximum(1,z["rna_n"][:,None])
    keep=z["rna_n"]>=2
    masks=lambda valid:(np.flatnonzero(valid&(z["split"]=="train")),np.flatnonzero(valid&(z["split"]=="test")))
    result={"composition":compare(z,ids,*masks(keep),composition,lock,"composition")}
    bc,mat=h5counts("atac");early_atac=[r for r in rows if r["assay"]=="atac" and r["day"]=="d2"]
    arr=aggregate(early_atac,ids,bc,mat)
    result["atac_peaks"]=compare(z,ids,*masks(z["atac_n"]>0),lambda fit:lsi(arr,fit),lock,"peak")
    source=np.load("../lcw_three_tests_20261202a/multiome.npz");rna=source["x"].mean(2);rr=[]
    for held in range(4):
        z=np.load("panels/CD34_"+str(held)+".npz");feat=z["gene_index"];tr=np.flatnonzero(z["split"]=="train")
        train=rna[tr][:,:,feat]
        weights=np.ones((len(tr)*3,));axis=Axis(train.reshape(len(weights),-1),weights/len(weights))
        X=axis.train;t=np.tile([0.,.2,1.],len(tr));mu=t.mean()
        coef=X.T@np.linalg.solve(X@X.T+np.eye(len(t))*10,t-mu)
        progress=(axis.linear(z["x"])@coef+mu).clip(0,1)[:,None]
        scores={}
        for n,blocks in [("common",{}),("RNA",{"x":z["x"]}),("progress",{"t":progress}),
                         ("combined",{"x":z["x"],"t":progress})]:
            model=Belief({k:v[tr] for k,v in blocks.items()},z["y"][tr])
            w=model.weights({k:v[[held]] for k,v in blocks.items()},1,lock["accepted"])
            scores[n]=float(np.sqrt(error(w@model.y,z["y"][[held]]).mean()))
        rr.append(scores)
    result["cd34_progress"]={"per_donor":rr,"donor_macro":{k:float(np.mean([r[k] for r in rr])) for k in rr[0]}}
    Path("view_checks.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result))
if __name__=="__main__":main()

