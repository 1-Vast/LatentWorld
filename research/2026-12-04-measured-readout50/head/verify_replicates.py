"""Independent functional endpoint checks for the two reserved-replicate analyses."""
import json
from itertools import combinations

import numpy as np
import pyreadr
from experiment import HOME, BASE, dump

root=BASE/"lcw_stage2_direction100_20261204/raw/es"
reference=json.loads((HOME/"confirmation.json").read_text())["CHLA9_low"]
diagnosis=json.loads((HOME/"technical.json").read_text())["CHLA9_low"]
actions=json.loads((HOME/"menus.json").read_text())["CHLA9_low"]
known={(v["stage"],v["lineage"]):v for v in actions}
observed={}
for stage in sorted({u for u,_ in known}):
    tab=pyreadr.read_r(str(root/(stage+"_cs_processed.rds")))[None]
    tab=tab.loc[~tab.drug.isin(["DMSO","STS"])].copy()
    for g in sorted({j for s,j in known if s==stage}):
        sub=tab[tab.ev_rep.astype(str)==g]
        sub=sub.loc[sub.dose_conc==sub.groupby("drug",observed=True).dose_conc.transform("min")]
        m=-sub.groupby(["drug","tech_rep"],observed=True).value_norm.mean().unstack().sort_index()
        labs=m.index.to_numpy().astype(str)
        values=m.to_numpy()
        checked=known[stage,g]
        assert sorted(checked["real"])==sorted(labs[np.isclose(values.mean(1),values.mean(1).max())])
        np.testing.assert_array_equal(checked["replicate_real"],labs[values.argmax(0)])
        observed[stage,g]=values
rot,whole,duo,all_stable,associated=0,0,0,0,0
for (s,g),(t,h) in combinations(observed,2):
    if s!=t or g==h: continue
    A=observed[s,g];B=observed[t,h];sa,sb=A.argmax(0),B.argmax(0)
    ua=(np.isclose(A,A.max(0),rtol=0,atol=1e-10).sum(0)==1);ub=(np.isclose(B,B.max(0),rtol=0,atol=1e-10).sum(0)==1)
    if ua.all() and ub.all() and len(set(sa))==len(set(sb))==1 and sa[0]!=sb[0]:all_stable+=1
    qualifying=False
    for rr in range(3):
        u,v=(rr+1)%3,(rr+2)%3
        if not (ua[[u,v]].all() and ub[[u,v]].all()) or sa[u]!=sa[v] or sb[u]!=sb[v] or sa[u]==sb[u]:continue
        qualifying=True
        rot+=1
        whole+=int(sa[rr]==sa[u] and sb[rr]==sb[u] and ua[rr] and ub[rr])
        duo+=int(A[sa[u],rr]>A[sb[u],rr] and B[sb[u],rr]>B[sa[u],rr])
    associated+=int(qualifying)
assert (rot,whole,duo,associated,all_stable)==(diagnosis["rotations"],diagnosis["full_confirm_count"],diagnosis["pair_confirm_count"],
                                        diagnosis["contexts"],len(reference["stable_distinct_pairs"]))

first=pyreadr.read_r(str(BASE/"lcw_switch50_20261203.eNV2CA/panscreen.rds"))[None]
follow=pyreadr.read_r(str(BASE/"lcw_midpoint_diagnosis100_20261203/raw/follow.rds"))[None]
physical=pyreadr.read_r(str(BASE/"lcw_midpoint_diagnosis100_20261203/raw/controls.rds"))[None]
sets=json.loads((HOME/"fixed_pair.json").read_text())
sets.append(json.loads((HOME/"author_controls.json").read_text()))
n=0
for rec in sets:
    ctrl="actions" in rec
    pair=["Clofarabine","Dasatinib"] if ctrl else ["Deguelin","YM155 (Sepantronium Bromide)"]
    table=physical if ctrl else follow
    for j,g in enumerate(rec["clones"]):
        x=first[(first.CellLine==g)&(first.Treatment=="Vemurafenib")&np.isclose(first.Dose.astype(float),.1)].set_index("Name").Toxicity
        observed_initial=x.loc[pair[0]]-x.loc[pair[1]]
        sub=table[(table.CellLine==g)&(abs(table.Dose.astype(float)-.1)<=.001)]
        m=sub.set_index("Drug")[["Toxicity_Rep1","Toxicity_Rep2"]] if ctrl else sub.pivot(index="Name",columns="Replicate",values="Toxicity")
        np.testing.assert_allclose(m.loc[pair[0]]-m.loc[pair[1]],rec["follow"][j],atol=1e-12,rtol=0)
        assert abs(rec["first"][j]-observed_initial)<1e-12
        n+=3
dump("replicate_verification.json",dict(chla_raw_menus=len(observed),distinct_stable_source_pairs=all_stable,
                                        pair_stage_contexts=associated,rotations=rot,held_well_full_confirmations=whole,
                                        held_well_pair_confirmations=duo,busch_fixed_pair_signature_checks=n))
