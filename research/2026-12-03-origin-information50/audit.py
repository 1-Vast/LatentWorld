"""Reconstruct immutable-input bounds, matched contrasts and prediction scores from held arrays."""
from pathlib import Path
import sys,itertools,json,hashlib
import numpy as np

def floor(y,labels,forecast):
    center=np.stack([y[labels==g].mean(0) for g in labels])
    err=float(np.mean((forecast-y)**2));within=float(np.mean((center-y)**2))
    calibration=float(np.mean((center-forecast)**2))
    assert abs(err-within-calibration)<1e-9
    total=float(np.mean((y-y.mean(0))**2))
    levels,cnt=np.unique(labels,return_counts=True)
    perms=[]
    for ix in itertools.combinations(range(len(y)),int(cnt[0])):
        mask=np.zeros(len(y),bool);mask[list(ix)]=True
        c=np.stack([y[mask==b].mean(0) for b in mask])
        perms.append(float(np.mean((y-c)**2)))
    return dict(rows=len(y),dimensions=y.shape[1],groups=cnt.tolist(),
                actual_rmse=err**.5,same_input_floor_rmse=within**.5,calibration_rmse=calibration**.5,
                within_observed_mse_fraction=within/err,held_total_mse=total,known_partition_between_fraction=1-within/total,
                equally_sized_partitions=len(perms),partition_tail=float(np.mean(np.array(perms)<=within+1e-12)))
def main():
    out={}
    count=0;errmax=0.
    s=json.loads(Path("summary.json").read_text())
    for tag,obj in s.items():
        if "rmse" not in obj:continue
        f=np.load("results/"+tag+".npz"); yy=f["truth"];ww=f["weights"];past=f["train_future"]
        assert not set(f["ids"])&set(f["groups_train"])
        np.testing.assert_allclose(ww.sum(1),1.,atol=1e-10)
        np.testing.assert_allclose(ww@past,f["belief"],atol=1e-10)
        for method,value in obj["rmse"].items():
            diff=abs(float(np.sqrt(np.mean(np.square(f[method]-yy))))-value)
            errmax=max(errmax,diff);count+=1
        # Recompute the energy score directly on individual future readouts.
        for i in range(len(yy)):
            if i not in (0,len(yy)-1): continue
            diff=0.
            for j,t in enumerate(past):
                diff+=ww[i,j]*float(ww[i]@np.linalg.norm(t-past,axis=1))
            independent=(ww[i]@np.linalg.norm(yy[i]-past,axis=1)-diff/2)/np.sqrt(yy.shape[1])
            errmax=max(errmax,abs(float(f["energy"][i])-independent));count+=1
    assert errmax<1e-9
    out["recomputed"]={"scores":count,"max_abs_error":errmax}
    a=np.load("results/G-csf.npz");b=np.load("results/M-csf.npz")
    ids,ia,ib=np.intersect1d(a["ids"],b["ids"],return_indices=True)
    truth=a["truth"][ia]-b["truth"][ib]
    def e(pred):return float(np.sqrt(np.mean((pred-truth)**2)))
    changes={k:a[k][ia]-b[k][ib] for k in ("common","belief","ridge","gate")}
    rng=np.random.default_rng(987);wrong=[];n=len(ids)
    for _ in range(100):
        cyc=rng.permutation(n);perm=np.arange(n);perm[cyc]=np.roll(cyc,1)
        wrong.append(e(changes["belief"][perm])**2)
    out["paired_arms"]=dict(clones=n,zero=e(np.zeros_like(truth)),**{k:e(v) for k,v in changes.items()},
                             wrong=float(np.sqrt(np.mean(wrong))))
    root=Path("../lcw_midpoint_diagnosis100_20261203").resolve()
    sys.path.insert(0,str(root))
    from data import busch,split
    import os
    prev=Path.cwd();os.chdir(root)
    try:d=busch()
    finally:os.chdir(prev)
    tr,te=split(d);labels=d.protocol[te];assert np.max(d.s[te].ptp(0))==0
    out["Busch"]={}
    for tag,y in (("normalized_RNA_displacement",d.delta),("absolute_log2TPM1",d.delta+d.run_parent)):
        predicted=np.stack([y[tr[d.protocol[tr]==g]].mean(0) for g in labels])
        out["Busch"][tag]=floor(y[te],labels,predicted)
    rr=json.loads(Path("rounds.json").read_text());inc=1.
    for row in rr:
        assert abs(inc-row["before"])<1e-12
        assert row["accepted"]==(row["candidate"]<inc-1e-10)
        if row["accepted"]:inc=row["candidate"]
    assert len(rr)==50 and len({(r["rank"],r["temperature"]) for r in rr})==50
    f=np.load("results/CellTag.npz")
    import pickle
    with open("results/CellTag.pkl","rb") as file:m=pickle.load(file)
    lock=json.loads(Path("lock.json").read_text())
    missing=m.weights({},7,lock["accepted"]);assert np.allclose(missing,m.prior[None,:])
    out["source_invariance"]=float(abs(missing@m.y-m.common).max())
    out["lock_sha256"]=hashlib.sha256(Path("lock.json").read_bytes()).hexdigest()
    Path("audit.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
if __name__=="__main__":main()

