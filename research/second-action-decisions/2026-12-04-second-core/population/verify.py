"""Independent replay and direct likelihood verification from stored arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np


def counts(d):
    return {s:dict(groups=len(set(d["group"][d["split"]==s])), trajectories=len(set(d["ids"][d["split"]==s])),
                   population_observations=int((d["split"]==s).sum())) for s in ("train","val","test")}


def joint_score(x,y,r,a,b):
    # Independent implementation via the full unwhitened joint covariance.
    k=a.shape[0]
    sigma=np.block([[a@a.T,a@r@b.T],[b@r.T@a.T,b@b.T]])
    sign,logdet=np.linalg.slogdet(sigma)
    assert sign>0
    e=np.column_stack((x,y))
    mah=np.einsum("ij,ji->i",e,np.linalg.solve(sigma,e.T))
    return .5*(mah+logdet+2*k*np.log(2*np.pi))/(2*k)


def main():
    replay=Path(Path("replay-dir.txt").read_text().strip())
    corr={}; maximum=0.; cells={}; matched={}
    originals=[Path(name+"-"+suffix+".npz") for name in ("Cuomo","Jerber")
               for suffix in ("features","rank-forecast","paths","sampling")]
    originals.append(Path("CD34-sampling.npz"))
    for p in originals:
        with np.load(p) as x,np.load(replay/p) as y:
            assert set(x)==set(y)
            corr[p.name]=len(x)
            for k in x:
                if np.issubdtype(x[k].dtype,np.floating):
                    delta=float(np.max(abs(x[k]-y[k])))
                    maximum=max(delta,maximum)
                    np.testing.assert_allclose(x[k],y[k],rtol=1e-7,atol=1e-9)
                else:np.testing.assert_array_equal(x[k],y[k])
    profiles={};exhaustive={};independent=0.
    for panel in ("Cuomo","Jerber"):
        with np.load(panel+"-features.npz") as f:
            profiles[panel]=counts(f);profiles[panel]["observed_features"]=len(f["genes"])
        recorded=json.loads(Path(panel+"-rank.json").read_text())["scores"]
        with np.load(panel+"-rank-forecast.npz") as f:
            roots=sorted({k.split("/")[0] for k in f})
            rows={}
            for k in recorded:
                centered=k.startswith("centered "); family=k.removeprefix("centered ")
                group_mse={}
                for r in roots:
                    obs=f[r+"/truth"];pred=f[r+"/"+family]
                    if centered:pred=pred-pred[:,:,3:4];obs=obs-obs[:,:,3:4]
                    sq=np.square(obs-pred).mean((1,2))
                    for g,e in zip(f[r+"/group"],sq):group_mse.setdefault(g,[]).append(float(e))
                estimate=np.sqrt(np.mean([np.mean(v) for v in group_mse.values()]))
                independent=max(independent,abs(estimate-recorded[k]["RMSE"]))
        with np.load(panel+"-paths.npz") as f:
            perm={};obs_={};legal=0
            for r in sorted({k.split("/")[0] for k in f}):
                a,b=[f[r+"/color"+n] for n in "12"]
                x=f[r+"/truth1"]-f[r+"/mu1"]; y=f[r+"/truth2"]-f[r+"/mu2"]
                names=[k.split("/")[1] for k in f if k.startswith(r+"/") and k.endswith("/R")]
                for name in names:
                    C=f[r+"/"+name+"/R"]
                    ll=joint_score(x,y,C,a,b)
                    original=f[r+"/score/NLL "+name]
                    independent=max(independent,float(np.max(abs(ll-original))))
                C=f[r+"/phase propagation/R"];groups=f[r+"/group"]
                for g in set(groups):
                    ix=np.where(groups==g)[0]
                    if len(ix)<=1:continue
                    src,tgt=[v.flatten() for v in np.meshgrid(ix,ix,indexing="ij")]
                    valid=src!=tgt
                    l=joint_score(x[src[valid]],y[tgt[valid]],C,a,b)
                    legal+=len(l)
                    perm.setdefault(str(g),[]).extend(l)
                    obs_.setdefault(str(g),[]).extend(joint_score(x[ix],y[ix],C,a,b))
            exhaustive[panel]=dict(legal_pairings=legal,own=float(np.mean([np.mean(v) for v in obs_.values()])),
                all_others=float(np.mean([np.mean(v) for v in perm.values()])))
    from prepare import DATA
    raw_names=[DATA,Path("/root/autodl-tmp/lcw_three_tests_20261202a/multiome.npz")]
    hashes={}
    for p in raw_names:
        h=hashlib.sha256()
        with p.open("rb") as f:
            while chunk:=f.read(1024*1024):h.update(chunk)
        hashes[str(p)]=h.hexdigest()
    with np.load(raw_names[0]) as a,np.load(raw_names[1]) as b:
        genes=len(np.intersect1d(a["feature_names"],b["gene"]))
    result=dict(complete_numeric_replay=corr,arrays=sum(corr.values()),max_replay_error=maximum,
                independent_scores_max_difference=float(independent),panels=profiles,all_legal_swaps=exhaustive,
                source_sha256=hashes,external_cd34_overlap=genes)
    assert independent<1e-6
    Path("verification.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__": main()
