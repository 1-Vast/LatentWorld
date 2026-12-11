"""Independent scoring, counterfactual held-label checks and study-specific plate controls."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import exposure as e


def mean_by_drug(g,x):
    return np.array([x[g==k].mean() for k in np.unique(g)])


d=e.load(); raw=np.load(e.ACTION);rna=np.load(e.RNA)
a=np.load("predictions.npz"); res=json.loads(Path("scores.json").read_text())
b=e.features(d); idx=np.arange(len(d["g"]))
first,last=raw["pairs"].T
assert np.array_equal(d["rows"],first)
plate=raw["group"][first];lastplate=raw["group"][last]
controls=np.unique(plate)
lookup={k:np.unique(lastplate[plate==k]).tolist() for k in controls}
id_unique_x=all(len(np.unique(d["x"][plate==k],axis=0))==1 for k in controls)
assert id_unique_x
losses=defaultdict(list); centered=defaultdict(list);unit=[];max_leak=0.;sample_total=0
for fold,(tr,te) in enumerate(e.folds(d["g"])):
    assert not set(d["g"][tr]).intersection(d["g"][te])
    assert np.array_equal(d["rows"][te],a[f"{fold}/test"])
    y=a[f"{fold}/truth"];unit.extend(d["g"][te]);sample_total+=len(te)
    chosen={k:tuple(v) for k,v in res["folds"][fold].items()}
    for name in res["scores"]:
        z=a[f"{fold}/{name}"];losses[name].extend(np.sqrt(((z-y)**2).mean(1)))
    altered={**d,"m":d["m"].copy(),"y":d["y"].copy()}
    altered["m"][te]+=20.;altered["y"][te]=100.
    case={"exposure":chosen["exposure"]}
    ob=dict((k,z) for k,c,z in e.predict(d,b,tr,te,chosen=case))
    alt=dict((k,z) for k,c,z in e.predict(altered,e.features(altered),tr,te,chosen=case))
    for name,z in ob.items():
        if name!="measured":max_leak=max(max_leak,float(np.nanmax(np.abs(z-alt[name]))))
    def offset(tgt):
        means={k: tgt[tr[plate[tr]==k]].mean(0) for k in controls}
        assert all(np.any(plate[tr]==k) for k in controls)
        return np.stack([means[k] for k in plate])
    ma,ya=offset(d["m"]),offset(d["y"])
    center={**d,"m":d["m"]-ma,"y":d["y"]-ya}
    grams={**b,"m":e.gram(center["m"])}
    centered["plate alone"].extend(e.err(ya[te],d["y"][te]))
    for fam,c,z in e.predict(center,grams,tr,te,chosen=chosen):
        centered[fam].extend(e.err(z+ya[te],d["y"][te]))
unit=np.array(unit)
max_rounding=0.
for k,x in losses.items():
    u=np.asarray(x);ok=np.isfinite(u)
    v=mean_by_drug(unit[ok],u[ok]).mean()
    max_rounding=max(max_rounding,abs(v-res["scores"][k]["rmse"]))
assert max_rounding<1.e-6 and max_leak<1.e-6
def calculate(tab):
    cleaned={}
    for k,x in tab.items():
        v=np.array(x);ok=np.isfinite(v)
        z=mean_by_drug(unit[ok],v[ok]);o=mean_by_drug(unit[ok],np.array(tab["exposure"])[ok])
        cleaned[k]=dict(rmse=float(z.mean()),matched_own=float(o.mean()),
                         independent_drugs=len(z),exposure_wins=int((o<z).sum()))
    return cleaned
diff=mean_by_drug(unit,np.array(losses["direct full"])-losses["direct nominal"])
rng=np.random.default_rng(884)
cur=d["curve"];p=np.searchsorted(e.LEVEL,d["dose"]);row=np.arange(len(p));coef=.5*np.log10(3.)
after=np.minimum(p+coef,3);lo=after.astype(int);weight=after-lo
it=(1-weight[:,None])*cur[row,lo]+weight[:,None]*cur[row,np.minimum(lo+1,3)]
fixed=(1-coef)*cur[row,p]+coef*cur[row,np.minimum(p+1,3)]
assert np.max(np.abs(it-fixed))<1.e-5
out=dict(start_unique=len(np.unique(d["x"],axis=0)),endpoint_controls_unique=len(np.unique(rna["vehicle"][last],axis=0)),
        start_plate_to_endpoint_plate=lookup,one_start_state_per_plate=bool(id_unique_x),paths=sample_total,
        independent_archive_recalc_max_delta=float(max_rounding),heldout_future_and_middle_change=float(max_leak),
        effective_dose_equals_fixed_next_dose_mixture_max_error=float(np.max(np.abs(it-fixed))),
        fixed_next_mix=float(coef),separate_train_plate_centering=calculate(centered),
        full_curve_minus_current_direct=dict(mean=float(diff.mean()),wins=int((diff<0).sum()),
        interval=np.quantile(diff[rng.integers(len(diff),size=(5000,len(diff)))].mean(1),[.025,.975]).tolist()))
Path("verification.json").write_text(json.dumps(out,indent=2))
