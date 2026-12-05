import hashlib
import itertools
import json
import sys
import csv
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
deps = ["lcw_three_tests_20261202a/deps-official", "lcw_server_rollout_20261201/deps", "lcw_functional_branch30_20261203/deps", "lcw_midpoint_diagnosis100_20261203/deps", "lcw_menu50_20261203.uE2PHH/deps"]
sys.path[:0] = [str(ROOT / d) for d in deps]
import numpy as np
import pandas as pd
import pyreadr
import rdata

BUS = ROOT / "lcw_midpoint_diagnosis100_20261203/raw"
PAN = ROOT / "lcw_switch50_20261203.eNV2CA/panscreen.rds"
EW = ROOT / "lcw_stage2_amplitude50_20261204/raw"
CH = ROOT / "lcw_stage2_direction100_20261204/raw/es"
sources = {}
def track(p):
    p = Path(p)
    sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return str(p)
def read(p):
    return pyreadr.read_r(track(p))[None]

def audit(groups, acts, fixed_pairs=(), coordinate_file=None):
    pair_indices = np.array(list(itertools.combinations(range(len(acts)), 2)))
    result = {}
    coords = []
    for stage, measures in groups.items():
        different = confirmed = screened = replicated = 0
        examples = []
        fixed = {f"{a} vs {b}": [0, 0, []] for a,b in fixed_pairs if a in acts and b in acts}
        winners = {}
        tied = 0
        for label, values in measures.items():
            assert values.shape[1] == len(acts) and np.isfinite(values).all()
            ws = []
            for row in values:
                ix = np.flatnonzero(row == row.max())
                ws.append(acts[ix[0]] if len(ix) == 1 else None)
            winners[label] = ws
            tied += sum(a is None for a in ws)
        for (lab1,v1),(lab2,v2) in itertools.combinations(measures.items(),2):
            w1, w2 = winners[lab1],winners[lab2]
            if None not in [w1[0],w2[0]] and w1[0] != w2[0]:
                different += 1
                if len(set(w1)) == 1 and len(set(w2)) == 1:
                    confirmed += 1
                    examples.append([lab1, w1[0], lab2, w2[0]])
            x,y = pair_indices.T
            sign1 = np.sign(v1[:,x] - v1[:,y])
            sign2 = np.sign(v2[:,x] - v2[:,y])
            start = sign1[0]*sign2[0] < 0
            end = start & (sign1==sign1[0]).all(0) & (sign2==sign2[0]).all(0)
            screened += int(sum(start))
            replicated += int(sum(end))
            if coordinate_file:
                coords.extend([stage, lab1, lab2, acts[x[j]], acts[y[j]], int(sign1[0,j])] for j in np.flatnonzero(end))
            for name,data in fixed.items():
                a,b = name.split(" vs ")
                f = np.sign(v1[:,acts.index(a)] - v1[:,acts.index(b)])
                s = np.sign(v2[:,acts.index(a)] - v2[:,acts.index(b)])
                if f[0]*s[0] < 0:
                    data[0] += 1
                    if (f==f[0]).all() and (s==s[0]).all():
                        data[1] += 1
                        data[2].append([lab1,lab2])
        ng=len(measures)
        result[stage] = dict(n_pop=ng, n_action=len(acts), opportunity_pop_pairs=ng*(ng-1)//2, ambiguous_reads=tied, top_discovery=different,top_confirm=confirmed,
                             all_pairs_discovery=screened, all_pairs_confirm=replicated, fixed_pairs=fixed, confirmed_top_examples=examples, winners=winners)
    if coordinate_file:
        with open(coordinate_file, "w", newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["stage","lineage_A","lineage_B","drug_1","drug_2","direction_drug1_minus_drug2_in_lineage_A"])
            writer.writerows(coords)
    return result

def busch():
    follow=read(BUS/"follow.rds")
    screen=read(PAN)
    follow=follow.loc[(np.abs(follow.Dose.astype(float)-.1)<=.001) & (follow.CellLine!="Parental")].copy()
    acts=sorted(follow.Name.astype(str).unique())
    print("Busch",list(screen.columns),sorted(screen.Screen.unique()),list(screen.CellLine.unique()), sorted(set(follow.Treatment)),flush=True)
    screen=screen.loc[(np.abs(screen.Dose.astype(float)-.1)<=1e-6)&(screen.Name.isin(acts))]
    shared={}
    tech={}
    primary={}
    for (stage,pop),table in follow.groupby(["Treatment","CellLine"],observed=True):
        m=table.pivot(index="Replicate",columns="Name",values="Toxicity").loc[["1","2"],acts].to_numpy()
        tech.setdefault(str(stage),{})[str(pop)]=m
        sub=screen[(screen.CellLine==pop)&(screen.Treatment==stage)]
        if len(sub)!=len(acts):continue
        assert sub.Screen.nunique()==1
        v=sub.set_index("Name").loc[acts].Toxicity.to_numpy()
        shared.setdefault(str(stage),{})[str(pop)]=np.vstack((v,m))
        primary[str(pop)]=dict(screen=int(sub.Screen.iloc[0]),stage=str(stage))
    fixed=[("Deguelin","YM155 (Sepantronium Bromide)"),("Clofarabine","Dasatinib")]
    def subset(group):
        return {g:{n:np.vstack([x[0],x[1:].mean(0)]) for n,x in z.items()} for g,z in group.items()}
    return dict(actions=acts, matched=primary, between_screen_follow_mean=audit(subset(shared),acts,fixed),
                between_screen_follow_both=audit(shared,acts,fixed), follow_only_technical=audit(tech,acts,fixed))
def a673():
    dr=rdata.conversion.convert(rdata.parser.parse_file(track(EW/"dr_A673.rds")))
    perdate=list(dr.values()); groups={}
    for s in "CFI":
        for g in (1,3,4,5):
            m=perdate[ord(s)-65][f"R{g}"]; cols=m.coords["dim_1"].values
            acts=sorted(str(x) for x in set(cols)-{"NaThio"})
            values=np.stack([-m.values[3,cols==a] for a in acts],axis=1)
            groups.setdefault(s,{})[f"R{g}"]=values
    return dict(actions=acts,triplets=audit(groups,acts,[tuple(acts[:2])],"a673_technical_confirmed_pairs.csv"))
def chla():
    rna=read(CH/"all_raw_counts.rds")
    ids=set(rna.sample_id.astype(str).unique())
    cycles=sum(([f"vdc{k}",f"ec{k}"] for k in range(1,6)),[])
    menus={key:{} for key in ["high","low"]}; missed=[]
    for n,cycle in enumerate(cycles):
        a=read(CH/f"{cycle}_cs_processed.rds")
        a=a.loc[~a.drug.isin(["DMSO","STS"])].copy()
        for c in ["drug","tech_rep","ev_rep"]: a[c]=a[c].astype(str)
        for g in range(1,8):
            now=f"{cycle}.{g}"; prev=f"{cycles[n-1]}.{g}" if n else "wt.0"
            if not (now in ids and prev in ids):continue
            sub=a[a.ev_rep==str(g)].groupby(["drug","dose_conc","tech_rep"],observed=True).value_norm.mean().unstack().sort_index()
            if not np.isfinite(sub.to_numpy()).all():
                missed.append(now)
                continue
            for key,me in menus.items():
                by=sub.groupby(level="drug",sort=True)
                view=by.tail(1) if key=="high" else by.head(1)
                acts=list(view.index.get_level_values("drug"))
                assert len(acts)==48
                me.setdefault(cycle,{})[str(g)]=-view[["1","2","3"]].to_numpy().T
    return dict(actions=acts,excluded=missed,**{k:audit(v,acts,[tuple(acts[:2])],f"chla_{k}_technical_confirmed_pairs.csv") for k,v in menus.items()})

if __name__=="__main__":
    result={}
    for f in [busch,a673,chla]:
        result[f.__name__]=f()
        result["source_sha256"]=sources
        Path("repeatability.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(f.__name__,"done",flush=True)

