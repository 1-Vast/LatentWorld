"""Count independent training clones and reproducible contrast signs before interpreting decision errors."""
import json
import numpy as np
import pyreadr
from experiment import HOME, BASE, dump

old=BASE/"lcw_midpoint_diagnosis100_20261203/raw"
tasks=[("main",["Deguelin","YM155 (Sepantronium Bromide)"],next(x for x in json.loads((HOME/"fixed_pair.json").read_text()) if x["clones"]==["C12","D4"])["historical_development_fit"]),
       ("control",["Clofarabine","Dasatinib"],json.loads((HOME/"author_controls.json").read_text())["training"])]
results={}
for panel,drugs,ids in tasks:
    data=pyreadr.read_r(str(old/("follow.rds" if panel=="main" else "controls.rds")))[None]
    key="Name" if panel=="main" else "Drug"
    sub=data[(data.CellLine.isin(ids))&(abs(data.Dose.astype(float)-.1)<=.001)&data[key].isin(drugs)]
    out={}
    for stage,df in sub.groupby("Treatment",observed=True):
        rows={}
        for clone,group in df.groupby("CellLine",observed=True):
            m=group.pivot(index="Name",columns="Replicate",values="Toxicity") if panel=="main" else group.set_index("Drug")[["Toxicity_Rep1","Toxicity_Rep2"]]
            dif=(m.loc[drugs[0]]-m.loc[drugs[1]]).to_numpy(float)
            assert dif.shape==(2,) and np.isfinite(dif).all()
            rows[str(clone)]=dif.tolist()
        means=np.array([np.mean(x) for x in rows.values()])
        out[str(stage)]=dict(clones=len(rows),mean=float(means.mean()),mean_range=[float(means.min()),float(means.max())],
                             both_front=[g for g,x in rows.items() if min(x)>0],both_second=[g for g,x in rows.items() if max(x)<0],
                             ambiguous=[g for g,x in rows.items() if min(x)<=0<=max(x)],functional_replicates=rows)
    assert sum(x["clones"] for x in out.values())==len(ids)
    results[panel]=dict(drugs=drugs,training=ids,by_prefix=out)
dump("training_support.json",results)
