"""Evaluate every single admissible displaced donor before averaging its loss."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np

OLD=Path("/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk")
sys.path.insert(0,str(OLD))
import temporal
import memory


def nll(q,y):
    return float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-14)).mean())


def rmse(q,y):
    return float(np.sqrt(np.square(q-y).mean()))


def source_metadata(name):
    formal=name in ("Cuomo","Jerber")
    if formal:
        d=np.load(name+".npz")
        return dict(zip(d["ids"],zip(d["groups"],d["donors"])))
    if (OLD/(name+".npz")).exists():
        d=np.load(OLD/(name+".npz"))
        return dict(zip(d["ids"],zip(d["groups"],d["groups"])))
    return {}


def audit(path,name,mode):
    nlegal=den=nrow=0
    records=[]; preserved=0.;reconstruction=0.
    mapping=source_metadata(name)
    formal=name in ("Cuomo","Jerber")
    with np.load(path) as z:
        fold=sorted({s.split("/")[0] for s in z})
        for f in fold:
            zz=lambda s:z[f+"/"+s]
            if mode in ("path","memory"):
                ids=zz("ids")
                gs=np.array([mapping[s][0] for s in ids])
                ds=np.array([mapping[s][1] for s in ids])
            else:
                gs=zz("group" if mode=="atlas" else "units")
                if formal:
                    d=np.load(name+".npz")
                    te=d["role"]=="test"
                    assert np.array_equal(gs,d["groups"][te])
                    ds=d["donors"][te]
                else:
                    ds=gs
            y=zz("truth")
            if mode=="atlas":
                own=zz("donor"); base=zz("skip"); recorded=zz("swap")
            elif mode=="bridge":
                own=zz("filter");base=zz("baseline");recorded=zz("swap")
            elif mode=="path":
                own=zz("persistent"); recorded=zz("swapped dependence")
                codes=np.array(list(product((0,1),repeat=int(np.log2(own.shape[-1])))))
                marginal=own@codes
            else:
                own=zz("memory"); recorded=zz("swapped memory");base=zz("edge source direct")
                odds=memory.logodds(own.reshape(*own.shape[:2],2,2,2).clip(1e-15))
            nrow+=len(y)
            for i in range(len(y)):
                cond=(gs==gs[i]) if formal else np.ones(len(y),bool)
                eligible=np.flatnonzero(cond&(ds!=ds[i]))
                den+=int(np.sum(ds!=ds[i]))
                nlegal+=len(eligible)
                if len(eligible)==0:
                    continue
                if mode in ("atlas","bridge"):
                    predictions=base[i]+own[eligible]-base[eligible]
                    loss=rmse
                elif mode=="path":
                    predictions=temporal.set_margins(own[eligible].copy(),np.broadcast_to(marginal[i],marginal[eligible].shape),codes)
                    preserved=max(preserved,float(abs(predictions@codes-marginal[i]).max()))
                    loss=nll
                else:
                    predictions=memory.build_memory(np.repeat(base[i:i+1],len(eligible),axis=0),odds[eligible])
                    expect=base[i].reshape(-1,2,2,2)
                    new=predictions.reshape(len(eligible),-1,2,2,2)
                    preserved=max(preserved,float(abs(new.sum(2)-expect.sum(1)).max()),float(abs(new.sum(4)-expect.sum(3)).max()))
                    loss=nll
                # Equal votes for actual donors even if they have several aliquots.
                per_miss=[]
                for who in np.unique(ds[eligible]):
                    per_miss.append(np.mean([loss(q,y[i]) for q in predictions[ds[eligible]==who]]))
                avg=predictions.mean(0)
                reconstruction=max(reconstruction,float(abs(avg-recorded[i]).max()))
                records.append((gs[i],ds[i],loss(own[i],y[i]),loss(avg,y[i]),np.mean(per_miss)))
    def by_group(ix):
        return np.array([np.mean([np.mean([row[ix] for row in records if row[0]==g and row[1]==d])
                                  for d in sorted({row[1] for row in records if row[0]==g})])
                         for g in sorted({row[0] for row in records})])
    def aggr(ix):
        return float(np.mean(by_group(ix))) if records else None
    delta=by_group(2)-by_group(4)
    rng=np.random.default_rng(49222)
    boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1) if records else []
    return {"scores_lower_is_better":"NLL" if mode in ("path","memory") else "RMSE",
        "swap_scope":"other canonical donor in same held culture" if formal else "other held source in same study, arm and time schedule",
        "evaluated_rows":nrow,"eligible_rows":len(records),
        "eligible_row_fraction":len(records)/nrow,"admissible_ordered_pairs":nlegal,
        "all_distinct_source_ordered_pairs_in_coheld_folds":den,"admissible_pair_fraction":nlegal/den if den else None,
        "eligible_held_groups":len({r[0] for r in records}),"own_on_eligible":aggr(2),
        "average_prediction_then_score":aggr(3),"score_each_mismatched_donor_then_average":aggr(4),
        "groups_own_better_than_single_swap":int((delta < -1e-12).sum()),
        "paired_group_difference_95_descriptive":np.quantile(boot,[.025,.975]).tolist() if records else None,
        "archived_mean_swap_reconstruction_max_error_on_eligible":reconstruction,"marginal_check_max_difference":preserved}


if __name__=="__main__":
    rows={}
    for mode,files,suffix in [
        ("path",OLD.glob("*-predictions.npz"),"-predictions"),
        ("memory",OLD.glob("*-memory.npz"),"-memory"),
        ("atlas",(OLD/"atlas").glob("*-pred.npz"),"-pred"),
        ("bridge",(OLD/"bridge").glob("*-forecasts.npz"),"-forecasts")]:
        for p in sorted(files):
            n=p.stem.removesuffix(suffix)
            # The review pre-specifies the original exercise and temporal cohorts.
            if n not in {"Cuomo","Jerber","Biddy","tcell","tcell4","strober","sleep","RE","CTRL"}:continue
            rows[mode+"/"+n]=audit(p,n,mode)
    for mode,suffix in [("atlas","-pred.npz"),("bridge","-forecasts.npz")]:
        p=Path(mode)/("Cuomo"+suffix)
        if p.exists():rows[mode+"/Cuomo-all-3points"]=audit(p,"Cuomo",mode)
    Path("singles.json").write_text(json.dumps(rows,indent=2))
