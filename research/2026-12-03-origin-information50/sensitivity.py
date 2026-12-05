"""Post-confirmation diagnostics. No new selection on the published outer outcomes."""
from collections import defaultdict
import csv,hashlib,json,pickle
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from belief import Belief,error
from confirm import score

def lsi(full,tr):
    detect=np.asarray((full[tr]>0).sum(0)).ravel()
    idf=np.log1p(len(tr)/np.maximum(1,detect))
    fr=(sparse.diags(1/np.maximum(1,np.asarray(full.sum(1)).ravel()))@full).multiply(idf).tocsr()
    fr.data=np.log1p(10000*fr.data)
    mean=np.asarray(fr[tr].mean(0)).ravel()
    var=np.asarray(fr[tr].power(2).mean(0)).ravel()-mean**2
    sel=np.argsort(-var,kind="stable")[:min(8000,sum(var>0))]
    fit=fr[tr][:,sel]; gram=(fit@fit.T).toarray()
    v,u=np.linalg.eigh(gram);ix=np.argsort(-v)[1:31]
    ix=ix[v[ix]>1e-9]
    return (fr[:,sel]@fit.T)@(u[:,ix]/np.sqrt(v[ix]))
def h5counts(name):
    with h5py.File("raw/"+name+".h5") as f:
        r=f["matrix"];bc=r["barcodes"].asstr()[:]
        arr=sparse.csr_matrix((r["data"][:].astype(float),r["indices"][:],r["indptr"][:]),shape=tuple(r["shape"][:][::-1]))
    return bc,arr
def aggregate(rows,ids,bc,counts):
    row={g:i for i,g in enumerate(ids)};col={b:i for i,b in enumerate(bc)}
    pairs=[(row[r["clone.id"]],col[r["cell.bc"].split("-atac-")[1]]) for r in rows if r["clone.id"] in row]
    ii,jj=zip(*pairs)
    assert len(set(jj))==len(jj)
    return sparse.csr_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(ids),len(bc)))@counts

def ci(a,b):
    delta=error(a[0],a[1])-error(b[0],b[1])
    rng=np.random.default_rng(831)
    boot=rng.choice(delta,(3000,len(delta)),replace=True).mean(1)
    return dict(mean=float(delta.mean()),limits=np.quantile(boot,[.025,.975]).tolist())
def main():
    z=np.load("panels/CellTag.npz");ids=z["group"];y=z["y"];s=z["split"];x=z["x"]
    lock=json.loads(Path("lock.json").read_text());report={}
    def test_one(label,xs,ys,keys,train,test,count):
        result,_,_=score(label,xs,ys,train,test,keys,np.full(len(ys),"one"),True,lock,np.minimum(count,3))
        return result
    train=np.flatnonzero(s=="train");test=np.flatnonzero(s=="test")
    pred=np.load("results/CellTag.npz");common=pred["common"];own=pred["belief"]
    report["RNA_gain"]=ci((common,y[test]),(own,y[test]))
    report["per_fate"]={str(c):dict(train_fraction=float(y[train,i].mean()),common=float(np.mean((common[:,i]-y[test,i])**2)),
                                      model=float(np.mean((own[:,i]-y[test,i])**2))) for i,c in enumerate(z["classes"])}
    with open("results/CellTag.pkl","rb") as f:model=pickle.load(f)
    h=test[z["rna_n"][test]>=2];halves=z["rna_half"][h];sizes=np.minimum(z["rna_n"][h],4)
    dist=cdist(halves[:,0],halves[:,1]);permute=np.random.default_rng(21)
    eligible=np.array([sum(sizes==k)>1 for k in sizes]);idx=np.arange(len(h))
    wrong=[]
    for k in range(100):
        pp=idx.copy()
        for size in np.unique(sizes):
            ix=permute.permutation(idx[sizes==size]);pp[ix]=np.roll(ix,1)
        wrong.append(dist[idx[eligible],pp[eligible]].mean())
    report["early_halves"]={"n":int(eligible.sum()),"same_distance":float(dist.diagonal()[eligible].mean()),"wrong_distance":float(np.mean(wrong)),
                           "rmse_common":float(np.sqrt(error(model.common,y[h]).mean())),
                           "rmse_each":[float(np.sqrt(error(model.weights({"state":halves[:,i]},len(h),lock["accepted"])@model.y,y[h]).mean())) for i in range(2)]}
    reps=z["rep"][test];good=(reps.sum(2)>0).all(1);pg=reps[good]/reps[good].sum(2,keepdims=True)
    report["replicate_check"]=[dict(n=int(good.sum()),common=float(np.sqrt(error(common[good],pg[:,i]).mean())),
                                   own=float(np.sqrt(error(own[good],pg[:,i]).mean()))) for i in range(2)]
    rows=list(csv.DictReader(open("raw/clone_map.csv")));a=[r for r in rows if r["assay"]=="atac" and r["day"]=="d2"]
    rr=[r for r in rows if r["assay"]=="rna" and r["day"]=="d5"];cl={k:i for i,k in enumerate(z["classes"])}
    bc,raw=h5counts("atac")
    # Independently reconstruct the hard outcomes and match the original public RNA schema.
    labs=defaultdict(lambda:np.zeros(len(cl)))
    for r in rr:labs[r["clone.id"]][cl[r["cell_type2"]]]+=1
    np.testing.assert_allclose(np.stack([labs[k]/labs[k].sum() for k in ids]),y)
    keep=np.flatnonzero(z["atac_n"]>0);i=ids[keep];tr=np.flatnonzero(s[keep]=="train");te=np.flatnonzero(s[keep]=="test")
    arr=aggregate(a,i,bc,raw);feat=lsi(arr,tr)
    for lab,blocks in (("peak",{"atac":feat}),("joint_peak",{"state":x[keep],"atac":feat})):
        report[lab]=test_one(lab,blocks,y[keep],i,tr,te,z["atac_n"][keep])
    rna=np.load("results/CellTag_state.npz");joint=np.load("results/CellTag_joint.npz");peak=np.load("results/joint_peak.npz")
    for name,p in (("bins",joint),("peaks",peak)):
        assert np.array_equal(rna["ids"],p["ids"])
        report["RNA_to_"+name+"_mse_gain"]=ci((rna["belief"],rna["truth"]),(p["belief"],p["truth"]))
    unseen=sorted(({r["clone.id"] for r in a}&set(labs))-set(ids),key=lambda k:hashlib.sha256(("origin50-celltag"+k).encode()).digest())
    allkeys=np.concatenate((i[tr],unseen));ys=np.stack([labs[k]/labs[k].sum() for k in allkeys])
    nr=len(tr);tr2=np.r_[np.arange(nr),nr+np.flatnonzero(np.arange(len(unseen))%5<3)]
    te2=nr+np.flatnonzero(np.arange(len(unseen))%5>=3);assert not set(allkeys)&set(i[te])
    ar=aggregate(a,allkeys,bc,raw)
    report["peak_only_new_origins"]=test_one("new_peak",{"atac":lsi(ar,tr2)},ys,allkeys,tr2,te2,np.ones(len(ys),int))
    report["n_early_atac_no_rna"]=len(unseen)
    Path("sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("verified",len(test),len(te),len(te2))
if __name__=="__main__":main()

