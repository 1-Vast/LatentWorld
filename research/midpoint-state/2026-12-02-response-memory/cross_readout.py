"""Post-selection paired diagnostic of first-step RNA and second-step readout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from verify_clone import DATA, HASH, Replay, avg_other, contrast, error, paired, ridge


def compare(a,b):
    return paired(a-b)


def run(data, folder, out):
    if sha256(data.read_bytes()).hexdigest()!=HASH:
        raise ValueError("Frozen clone archive required")
    with np.load(data,allow_pickle=False) as d:
        ids,x,counts=d["clone"],d["x"],d["count"]
    mid=(counts[:,1:3]>0).all(1)
    end=(counts[:,3:5]>0).all(1)
    usable=(counts[:,0]>0)&(mid|end)
    ids,x,mid,end=ids[usable],x[usable],mid[usable],end[usable]
    fold=np.zeros(len(x),int)
    strata=2*mid+end
    for s in np.unique(strata):
        order=sorted(np.flatnonzero(strata==s),key=lambda j:sha256(f"v4-outer/{ids[j]}".encode()).digest())
        fold[order]=np.arange(len(order))%5
    configs=json.loads((folder/"frozen.json").read_bytes())
    first,second=[],[]
    out.mkdir(parents=True,exist_ok=True)
    for f in range(5):
        fit=fold!=f
        held=~fit
        m=mid[held]
        e=end[held]
        measurements=x[held]
        both=fit&mid&end
        path=folder/f"fold{f}"
        model=Replay(path/"open.pt",configs[str(f)]["open"])
        assert not set(ids[both]).intersection(ids[held])
        z0=np.repeat(model.encode(measurements[:,0],model.w["xmean"])[:,None,:],2,axis=1)
        z4=model.step(z0,48.,48.)
        predicted_rna=model.w["mmean"]+model.linear(z4,"decode")
        rna_diff=contrast(predicted_rna)
        true4=contrast(measurements[m,1:3])
        pred4=rna_diff[m]
        base4=contrast(x[fit&mid,1:3]).mean(0)
        simple4=ridge(x[fit&mid,0],contrast(x[fit&mid,1:3]),measurements[m,0])
        mid_loss=dict(own=error(true4,pred4), common=error(true4,base4),
                      wrong=avg_other(error(true4[:,None],pred4[None])),direct_ridge=error(true4,simple4))
        first.append(mid_loss)
        est=dict(native=model.continuation(z4[e]),
                 pred_shared=model.continuation(model.encode(predicted_rna[e],model.w["mmean"])))
        train4=contrast(x[both,1:3])
        train6=contrast(x[both,3:5])
        est["pred_ridge"]=ridge(train4,train6,rna_diff[e])
        endpoint=contrast(measurements[e,3:5])
        est["common"]=np.broadcast_to(contrast(x[fit&end,3:5]).mean(0),endpoint.shape)
        paired_mid=m[e]
        est["real_shared"]=np.full_like(endpoint,np.nan)
        est["real_ridge"]=np.full_like(endpoint,np.nan)
        est["real_shared"][paired_mid]=model.continuation(model.encode(measurements[e][paired_mid,1:3],model.w["mmean"]))
        est["real_ridge"][paired_mid]=ridge(train4,train6,contrast(measurements[e][paired_mid,1:3]))
        with np.load(path/"test.npz",allow_pickle=False) as prior:
            np.testing.assert_array_equal(ids[held][e],prior["ids"])
            np.testing.assert_array_equal(ids[fit],prior["train_ids"])
            np.testing.assert_allclose(est["native"],prior["open"],rtol=0,atol=3e-6)
            np.testing.assert_allclose(est["real_shared"],prior["observed_restart"],rtol=0,atol=3e-6,equal_nan=True)
            np.testing.assert_allclose(est["real_ridge"],prior["teacher"],rtol=0,atol=1e-8,equal_nan=True)
        se={name:error(endpoint,prediction) for name,prediction in est.items()}
        for key in ("pred_shared","pred_ridge","real_shared","real_ridge"):
            mat=error(endpoint[:,None],est[key][None])
            # Use complete D4/D6 peers for all four wrong assignments on the paired subset.
            mat[:,~paired_mid]=np.nan
            se[key+"_wrong15"]=np.where(paired_mid,avg_other(mat),np.nan)
        second.append(se)
        np.savez_compressed(out/f"fold{f}.npz",mid_ids=ids[held][m],end_ids=ids[held][e],
             fit_ids=ids[fit],ridge_train_ids=ids[both],true4=true4,pred4=pred4,base4=base4,
             simple4=simple4,truth=endpoint,complete=paired_mid,**est)
    a={k:np.concatenate([p[k] for p in first]) for k in first[0]}
    b={k:np.concatenate([p[k] for p in second]) for k in second[0]}
    complete=np.isfinite(b["real_ridge"])
    assert len(a["own"])==114 and len(b["native"])==44 and complete.sum()==15
    cells=["pred_shared","real_shared","pred_ridge","real_ridge"]
    common_stats={k:float(b[k][complete].mean()) for k in cells+["native","common"]}
    return dict(n_mid=114,n_end=44,n_both=15,
        first_step=dict(rmse={k:float(v.mean()) for k,v in a.items()},
                        own_minus={k:compare(a["own"],a[k]) for k in ("common","wrong","direct_ridge")}),
        complete=dict(rmse=common_stats,
            real_minus_pred_shared=compare(b["real_shared"],b["pred_shared"]),
            real_minus_pred_ridge=compare(b["real_ridge"],b["pred_ridge"]),
            ridge_minus_shared_on_pred=compare(b["pred_ridge"][complete],b["pred_shared"][complete]),
            ridge_minus_shared_on_real=compare(b["real_ridge"],b["real_shared"]),
            pred_shared_minus_native=compare(b["pred_shared"][complete],b["native"][complete]),
            own_minus_wrong={k:compare(b[k],b[k+"_wrong15"]) for k in cells}),
        deploy=dict(rmse={k:float(b[k].mean()) for k in ("native","pred_shared","pred_ridge","common")},
            pred_ridge_minus_native=compare(b["pred_ridge"],b["native"]),
            pred_shared_minus_native=compare(b["pred_shared"],b["native"]),
            pred_ridge_minus_common=compare(b["pred_ridge"],b["common"])),
        unit="clone", source_sha256=HASH, script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--clones",type=Path,required=True,help="Completed source run containing frozen.json")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=run(args.data,args.clones,args.out)
    (args.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(result,allow_nan=False))
