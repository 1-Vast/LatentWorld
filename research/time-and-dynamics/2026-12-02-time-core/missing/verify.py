"""Independently reconstruct both studies' endpoints and metrics from the input panels."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2]
PREVIOUS = RESEARCH/"time-and-duration/2026-12-02-time-model"
HUMAN = {"cuomo":RESEARCH/"2026-12-01-server-rollout/inputs/cuomo.npz",
         "jerber":RESEARCH/"2026-12-01-partial-observation/intervals/jerber_means.npz"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def endpoint(name):
    if name not in HUMAN:
        with np.load(PREVIOUS/"wot.npz") as w:
            ix = np.where((w["condition"]==name.split("_")[0]) & (w["batch"]=="C2"))[0]
            ix = ix[np.argsort(w["days"][ix])]
            return w["x"][None,ix],np.array(["C2"]),w["days"][ix]
    with np.load(HUMAN[name]) as d:
        if name=="cuomo":
            active = (d["split"]=="test") & (d["cells"]>=10).all(1)
            group, days = d["experiment"],np.arange(4.)
        else:
            active = (d["unit"]=="pool1") & (d["counts"]>=10).all(1)
            group, days = d["donor"],d["days"].astype(float)
        active &= np.isfinite(d["mean"]).all((1,2))
        return d["mean"][active],group[active],days


def rescore(saved, truth, group, pairs):
    np.testing.assert_array_equal(saved.shape, truth.shape)
    assert np.isfinite(saved).all()
    distance = np.linalg.norm(truth-saved,axis=2) / truth.shape[2]**.5
    horizon = pairs[:,1]-pairs[:,0]
    by_group = {str(g):{str(h):distance[np.ix_(group==g,horizon==h)].mean() for h in sorted(set(horizon))}
                for g in np.unique(group)}
    horizon_mean = {h:np.mean([v[h] for v in by_group.values()]) for h in next(iter(by_group.values()))}
    return np.mean(list(horizon_mean.values())),horizon_mean,by_group


def previous():
    final,dev=read(PREVIOUS/"test.json"),read(PREVIOUS/"development.json")
    assert final["development_sha256"]==digest(PREVIOUS/"development.json")
    for filename,h in dev["code_sha256"].items():
        assert digest(PREVIOUS/filename)==h
    assert dev["protocol_sha256"]==digest(PREVIOUS/"PROTOCOL.md")
    for dataset,path in {**HUMAN,"wot":PREVIOUS/"wot.npz"}.items():
        assert digest(path)==final["input_sha256"][dataset]
    rows = dev["rows"]
    assert len(rows)==10 and rows==read(PREVIOUS/"development_before_retry.json")["rows"]
    accepted = []
    parent, best = rows[0]["parent"],1.
    for i,row in enumerate(rows,1):
        obj = np.mean([s["macro"]/dev["denominators"][k] for k,s in row["raw"].items()])
        assert row["round"]==i and row["parent"]==parent and abs(obj-row["score"])<1e-12
        assert row["accepted"]==bool(obj<best*.998)
        if row["accepted"]:
            accepted.append(i)
            parent,best = row["candidate"],obj
    assert parent==dev["incumbent"]
    main,weak,time = [],[],[]
    def compare(target, p, keys, x,g, paths, prefix=""):
        y=x[:,paths[:,1]]
        np.testing.assert_array_equal(y,p[prefix+"truth"])
        for name,entry in keys.items():
            score,h,by=rescore(p[prefix+name],y,g,paths)
            check=[abs(score-entry["macro"])]
            check.extend(abs(v-entry["horizon"][k]) for k,v in h.items())
            check.extend(abs(np.mean(list(v.values()))-entry["group_macro"][k]) for k,v in by.items())
            target.append(max(check))
    for name in HUMAN:
        x,g,t=endpoint(name)
        with np.load(PREVIOUS/(name+"_pred.npz")) as p:
            np.testing.assert_array_equal(g,p["group"])
            compare(main,p,final[name]["scores"],x,g,p["pairs"])
    with np.load(PREVIOUS/"wot_pred.npz") as p:
        for key,entry in final["wot"].items():
            x,g,t=endpoint(key)
            compare(main,p,entry["scores"],x,g,p[key+"_pairs"],key+"_")
    for name,records in read(PREVIOUS/"weak_time.json").items():
        x,g,t=endpoint(name)
        with np.load(PREVIOUS/("weak_"+name+".npz")) as p:
            compare(weak,p,{k:v["forecast"] for k,v in records["methods"].items()},x,g,p["pairs"])
            for k,v in records["methods"].items():
                a=abs(p[k+"_phase"]-t)
                time.append(abs(np.mean([a[g==unit].mean() for unit in np.unique(g)])-v["time_mae"]))
    assert max(main+weak+time)<1e-12
    return dict(accepted=accepted,main_count=len(main),main_max=max(main),weak_count=len(weak),
                weak_max=max(weak),time_count=len(time),time_mae_max=max(time))


def new():
    final,dev=read(HERE/"test.json"),read(HERE/"development.json")
    assert final["development"]==digest(HERE/"development.json")
    assert dev["code"]==digest(HERE/"experiment.py") and dev["protocol"]==digest(HERE/"PROTOCOL.md")
    best,parent=1.,dev["rounds"][0]["parent"]
    selected=[]
    for i,row in enumerate(dev["rounds"],1):
        val={k:v/dev["denominators"][k] for k,v in row["rmse"].items()}
        obj=np.mean([val["cuomo"],val["jerber"],np.mean([val[k] for k in ("Dox","2i","serum")])])
        assert i==row["round"] and row["parent"]==parent and abs(obj-row["objective"])<1e-12
        assert row["keep"]==bool(obj<.998*best)
        if row["keep"]:
            best,parent=obj,row["proposal"]
            selected.append(i)
    assert len(dev["rounds"])==10 and parent==dev["chosen"]
    errors,maes=[],[]
    for name,arms in final["scores"].items():
        x,g,t=endpoint(name)
        with np.load(HERE/(name+".npz")) as p:
            pairs=p["pairs"]
            starts=np.unique(pairs[:,0])
            y=x[:,pairs[:,1]]
            np.testing.assert_array_equal(y,p["truth"])
            np.testing.assert_array_equal(g,p["groups"])
            np.testing.assert_array_equal(t*24,p["hours"])
            if name.endswith("_gaps"):
                assert not np.isin(t[starts]*24,p["train_hours"]).any()
            for k,entry in arms.items():
                m,h,group=rescore(p[k],y,g,pairs)
                delta=[abs(m-entry["rmse"]),*(abs(v-entry["horizon"][i]) for i,v in h.items())]
                delta.extend(abs(v-entry["group_horizon"][gid][hop]) for gid,row in group.items() for hop,v in row.items())
                errors.append(max(delta))
                e=abs(p[k+"_phase"][:,starts]/24-t[starts])
                mask=p[k+"_missing"]
                assert abs(mask.mean()-entry["missing_fraction"])<1e-12
                ma=abs(np.mean([e[g==u].mean() for u in np.unique(g)])-entry["time_mae_days"])
                masked=[e[g==u][mask[g==u]].mean() for u in np.unique(g) if mask[g==u].any()]
                if masked: ma=max(ma,abs(np.mean(masked)-entry["missing_mae_days"]))
                else: assert entry["missing_mae_days"] is None
                maes.append(ma)
    assert max(errors+maes)<1e-12
    return dict(accepted=selected,arrays=len(errors),future_max=max(errors),time_mae_max=max(maes))


def raw():
    import h5py
    from scipy.sparse import csc_matrix
    tar=RESEARCH.parent/"datatset/Waddington-OT/GSE115943_RAW.tar"
    assert digest(tar)==read(PREVIOUS/"wot_source.json")["archive_sha256"]
    result={}
    with np.load(PREVIOUS/"wot.npz") as p, tarfile.open(tar) as source:
        files={entry.name.split("_")[0]:entry for entry in source if entry.name.endswith(".h5")}
        for c in ("Dox","2i","serum"):
            for batch in ("C1","C2"):
                ids=np.flatnonzero((p["condition"]==c)&(p["batch"]==batch))
                # Different early/interior libraries from the author's previous six spot checks.
                ix=ids[np.argsort(p["days"][ids])][2 if batch=="C2" else -3]
                gsm=str(p["gsm"][ix])
                with h5py.File(io.BytesIO(source.extractfile(files[gsm]).read())) as f:
                    grp=f["mm10"]
                    counts=csc_matrix((grp["data"][:],grp["indices"][:],grp["indptr"][:]),shape=grp["shape"][:])
                    total=np.asarray(counts.sum(0)).ravel()
                    keep=total>=500
                    assert keep.sum()==p["n"][ix]
                    ix_by_id={s:i for i,s in enumerate(grp["genes"].asstr()[:])}
                    subset=counts[[ix_by_id[v] for v in p["gene"]]][:,keep].toarray()
                    measured=np.log1p(subset*1e4/total[keep]).mean(1)
                    result[gsm]=float(abs(measured-p["x"][ix]).max())
    assert max(result.values())<1e-12
    return result


def open_loop_checks():
    from experiment import panels, metrics
    chosen=read(HERE/"development.json")["chosen"]
    drift=[]
    substitute=[]
    with redirect_stdout(sys.stderr):
        held_out=panels("test")
    duration_check={}
    old=read(PREVIOUS/"test.json")["wot"]
    for name,panel in held_out.items():
        if name in ("Dox","2i","serum"):
            duration_check[name]={}
            for dt,old_arm in (("actual","chosen"),("uniform","uniform_duration")):
                forecast=panel.predict(chosen,mask="known",duration=dt)
                score=metrics(panel,*forecast)
                expected=old[name+"_matched"]["scores"][old_arm]
                err=max(abs(score["horizon"][key]-v) for key,v in expected["horizon"].items())
                assert err<1e-12 and abs(expected["macro"]-score["rmse"])<1e-12
                duration_check[name][dt]={"group_horizon_macro":score["rmse"],"hop_4":score["horizon"]["4"]}
        first=panel.pairs[0,0]
        panel.pairs=panel.pairs[panel.pairs[:,0]==first]
        pred,_,_=panel.predict(chosen)
        panel.x[:,first+1:]=93.81
        altered,_,_=panel.predict(chosen)
        substitute.append(abs(pred-altered).max())
        start=panel.x[:,first]
        pos,w=panel.locate(chosen,start)
        longest=max(panel.pairs[:,1])
        total=panel.hours[longest]-panel.hours[first]
        one=panel.forecast(start,pos,w,[total])[-1]
        split=panel.forecast(start,pos,w,[.27*total,.73*total])[-1]
        zero=panel.forecast(start,pos,w,[0.])[-1]
        drift.extend([abs(one-split).max(),abs(zero-start).max()])
    assert max(substitute)==0 and max(drift)<1e-11
    return {"future_sentinel_max":max(substitute),"repartition_and_identity_max":max(drift),
            "known_start_complete_c1_duration_replication":duration_check}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw-wot",action="store_true",help="verify six new GSE115943 libraries from the original tar")
    raw_wot=parser.parse_args().raw_wot
    receipt={"received":previous(),"new":new(),"rollout_checks":open_loop_checks()}
    if raw_wot: receipt["new_raw_library_max"]=raw()
    print(json.dumps(receipt,indent=2))
