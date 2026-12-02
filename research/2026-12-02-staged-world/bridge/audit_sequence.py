"""Independent source/weight replay of sequence calibration; no fitting of the RNA codecs."""
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent


def norm(x):
    return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-6)


def error(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def main():
    inputs=np.load(HERE.parent/"drug/panel.npz")
    pb=np.load(HERE.parent/"pretrain/data/pbmc_transfer.npz")
    hist=np.load(HERE.parents[1]/"2026-12-01-partial-observation/intervals/jerber_means.npz")
    w=np.load(HERE/"codec-and-slopes.npz")
    p=np.load(HERE/"predictions.npz")
    col=lambda panel,k:[list(panel[k]).index(g) for g in w["genes"]]
    pbfit=norm(pb["x"][:,col(pb,"gene")])[pb["split"]=="train"]
    np.testing.assert_allclose(w["center"],pbfit.mean(0),atol=1e-6)
    np.testing.assert_allclose(w["scale"],np.maximum(pbfit.std(0),.1),atol=1e-6)
    h=norm(hist["mean"][:,:,col(hist,"gene")])
    ok=np.isfinite(h).all((1,2))&(hist["counts"]>=10).all(1)
    test=ok&(hist["unit"]=="pool1")
    train=ok&(hist["unit"]=="pool10")&~np.isin(hist["donor"],hist["donor"][test])
    assert len(set(hist["donor"][train])&set(hist["donor"][test]))==0
    np.testing.assert_allclose(h[test,1:].reshape(-1,64),p["stage1_truth"])
    assert set(inputs["geo_key"]).isdisjoint(inputs["chemicals"])
    assert np.array_equal(inputs["chemicals"][p["ids"]],inputs["drug"])
    geo=norm(inputs["geo"])
    np.testing.assert_allclose(geo[:,2:4],p["sequence_truth"])
    fp=inputs["geo_fp"]
    actions=[]
    for fingerprint,dose in ((fp[0],2000.),(np.zeros(128),0.),(fp[1],10000.)):
        d=np.log10(1+dose)/4
        actions.append(np.r_[fingerprint,fingerprint*d,d,1.,d])
    aux={}
    diffs=[]
    for arm in ("random","P02","P07"):
        def codec(v,side):
            base=arm+"_"+side+"."
            a=v@w[base+"0.weight"].T+w[base+"0.bias"]
            return (a*ndtr(a))@w[base+"2.weight"].T+w[base+"2.bias"]
        z=codec((geo-w["center"])/w["scale"],"encoder")
        for inherit in ("0","1"):
            key=arm+inherit
            for fold in range(5):
                prefix=key+f"_fold{fold}_"
                dm,bias,W,sd,m,ma,sa=[w[prefix+name] for name in ("dm","bias","w","sz","mz","ma","sa")]
                def components(pos,act):
                    v=bias+((pos-m)/sd-dm[:24])@W[:24]
                    u=((act-ma)/sa-dm[24:])@W[24:]
                    return np.column_stack((v,u))
                for n in range(2):
                    other=z[1-n]
                    for tag in ("open","calibrated","direct","restart"):
                        rows=[];targets=[]
                        for dest,a in ((1,0),(2,1),(3,2)):
                            i=0 if dest==1 or tag=="direct" else 1
                            cols=components(other[i],actions[a])
                            if tag=="direct" and dest>1:
                                cols=cols+components(other[i],actions[0])
                            rows.append(cols);targets.append((other[dest]-other[i])/sd)
                        X=np.vstack(rows)
                        gain=np.ones(2) if tag=="open" else np.linalg.solve(X.T@X+.1*np.eye(2),X.T@np.concatenate(targets))
                        origin=z[n,1] if tag=="restart" else z[n,0]
                        for b in (0,1):
                            middle=origin if tag=="restart" else origin+sd*(components(origin,actions[0])@gain)
                            step_from=origin if tag=="direct" else middle
                            out=middle+sd*(components(step_from,actions[b+1])@gain)
                            observed=geo[n,1] if tag=="restart" else geo[n,0]
                            y=observed+(codec(out,"decoder")-codec(origin,"decoder"))*w["scale"]
                            diffs.append(np.max(abs(y-p[key+"_"+tag][fold,n,b])))
            peak=p[key+"_calibrated"][:,:,1]-p[key+"_calibrated"][:,:,0]
            aux[key]=float(error(peak).mean())
    assert max(diffs)<1e-4
    ids=p["ids"]
    RNA=error(norm(inputs["source"])-p["y"])
    out=dict(sequence_vectors=len(diffs),worst_coordinate_error=float(max(diffs)),
             pbmc_training_cells=len(pbfit),jerber_histories=[int(train.sum()),int(test.sum())],
             sci_plex_chemicals=len(inputs["chemicals"]),wells=len(ids),
             jerber_persistence=float(error(np.diff(h[test],axis=1)).mean()),
             sciplex_persistence_macro=float(np.mean([RNA[ids==i].mean() for i in set(ids)])),
             geo_start_persistence=error(geo[:,2:4]-geo[:,:1]).mean(0).tolist(),
             geo_mid_persistence=error(geo[:,2:4]-geo[:,1:2]).mean(0).tolist(),
             geo_null_contrast=float(error(geo[:,3]-geo[:,2]).mean()),calibrated_contrast_size=aux)
    (HERE/"sequence-audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
