"""Transport measured functional profiles and compare capacity-matched direct baselines."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

import rerank as rr


def sarcoma():
    d = rr.load("sarcoma"); out = {}
    for upper in (4,5):
        baseline = d["parental_utility"][:,:upper]
        end = d["y"][:,:upper].reshape(2,4,upper)
        methods = defaultdict(list)
        for g in (0,1):
            o = 1-g
            change = end[o] - baseline[o]
            ref = np.broadcast_to(baseline[g],change.shape)
            for k,v in {"common":end[o],"own origin":ref,"same first":ref+change,
                        "all firsts":ref+change.mean(0),"other parent origin + same first":end[o]}.items():
                methods[k].extend(rr.measure(np.argsort(-v,axis=1),end[g]).tolist())
        out[upper] = {k:np.mean(v,0).tolist() for k,v in methods.items()}
    return out


def chla():
    root = Path("/root/autodl-tmp/lcw_stage2_direction100_20261204/raw/es")
    names = [f"{a}{i}" for i in range(1,6) for a in ["vdc","ec"]]
    table = {}; acts = None
    for j,n in enumerate(names):
        t = pyreadr.read_r(str(root / (n+"_cs_processed.rds")))[None]
        t = t[~t.drug.isin(["DMSO","STS"])]
        for s,v in t.groupby("ev_rep",observed=True):
            if str(s) not in [str(i) for i in range(1,8)]:continue
            a = v.pivot_table(index=["drug","dose_conc"],columns="tech_rep",values="value_norm",
                              aggfunc="mean",observed=True).sort_index()
            a = a.groupby(level=0,observed=True).head(1).reindex(columns=["1","2","3"])
            labels = [(str(drug),float(dose)) for drug,dose in a.index]
            if len(labels)!=48 or not np.isfinite(a.to_numpy()).all():continue
            if acts is None:acts=labels
            assert labels==acts, (n,s,"dose label changed")
            table[j,str(s)] = -a.to_numpy()
    origin = {}
    b = rr.load("CHLA")
    for i,(s,g) in enumerate(zip(b["stage"],b["group"])):
        j=names.index(s)
        origin[j-1,g]=b["start"][i]
        origin[j,g]=b["middle"][i]
    return table,origin


def design(table,rna,steps,rotation,with_rna):
    groups=sorted({g for j,g in table})
    tr_rows = []; other=[x for x in range(3) if x!=rotation]
    for j,g in sorted(table):
        m=(j+steps,g)
        if m not in table or (with_rna and (j,g) not in rna):continue
        x=table[j,g][:,rotation]
        if not np.isfinite(x).all():continue
        end=table[m][:,other].mean(1)
        if not np.isfinite(end).all():continue
        feat=x if not with_rna else np.r_[x,rna[j,g] * np.sqrt(len(x)/len(rna[j,g]))]
        tr_rows.append((g,j,x,end,feat))
    return (np.asarray(z) for z in zip(*tr_rows))


def score(table,rna,steps,with_rna):
    measures=defaultdict(lambda:defaultdict(list)); prediction=[]; max_tel=0.; checked=0
    cfgs=[(k,a) for k in ("linear","rbf") for a in (.1,1.,4.)]
    for rep in range(3):
        g,s,x,y,feat=design(table,rna,steps,rep,with_rna)
        if len(np.unique(g))<3:return None
        def direct(ta,ev,cfg):
            # Same origins, assays, stages and test menus as the dynamical estimator.
            b = rr.stage(y,s,ta,s[ev])
            rc = y[ta]-rr.stage(y,s,ta,s[ta])
            return b + rr.ridge(feat[ta],feat[ev],s[ta],s[ev],*cfg) @ rc
        for test in np.unique(g):
            tr=np.flatnonzero(g!=test);te=np.flatnonzero(g==test)
            te=te[np.isin(s[te],s[tr])]
            if not len(te):continue
            losses=defaultdict(list)
            for val in np.unique(g[tr]):
                i=tr[g[tr]!=val];v=tr[g[tr]==val]
                v=v[np.isin(s[v],s[i])]
                if not len(v):continue
                for cfg in cfgs:
                    h=rr.measure(np.argsort(-direct(i,v,cfg),1),y[v])
                    losses[cfg].append(np.mean(h[:,0]+h[:,1]))
            cfg=min(cfgs,key=lambda c:np.mean(losses[c])) if losses else cfgs[0]
            mx=rr.stage(x,s,tr,s[te]);my=rr.stage(y,s,tr,s[te]);ref=x[te]
            methods={"shared":my,"carry":ref,"same stage":ref+my-mx,
                     "static mean offset":ref+(y[tr]-x[tr]).mean(0),
                     "direct":direct(tr,te,cfg)}
            # For a source with RNA, concatenate independently kernelized modalities to
            # give the direct model equal opportunity to use small functional panels.
            if with_rna:
                wb=rr.ridge(x[tr],x[te],s[tr],s[te],*cfg)
                wt=rr.ridge(feat[tr],feat[te],s[tr],s[te],*cfg)
                methods["equal modality direct"]=my+(.5*wb+.5*wt)@(y[tr]-rr.stage(y,s,tr,s[tr]))
            for key,est in methods.items():
                val=rr.measure(np.argsort(-est,1,kind="stable"),y[te])
                measures[key][test].extend(val.tolist())
                prediction.append((key,str(test),rep,te.tolist(),est.tolist(),y[te].tolist()))
            # Test whether two mean changes are equivalent to endpoint-centering at equal sources.
            if steps==2:
                for i in te:
                    j=int(s[i]);gs=[o for o in np.unique(g[tr]) if all((j+k,o) in table for k in (0,1,2))]
                    if len(gs)<1:continue
                    a=np.mean([table[j,o][:,rep] for o in gs],0)
                    b=np.mean([table[j+1,o].mean(1) for o in gs],0)
                    c=np.mean([np.delete(table[j+2,o],rep,1).mean(1) for o in gs],0)
                    max_tel=max(max_tel,float(abs(((x[i]+b-a)+c-b)-(x[i]+c-a)).max()));checked+=1
    info={k:dict(values=np.mean([np.mean(z,0) for z in v.values()],0).tolist(),
                 source={g:np.mean(z,0).tolist() for g,z in v.items()})
          for k,v in measures.items()}
    return dict(methods=info,distinct=len(set(g)),menus=len(g),max_equivalent_two_step_error=max_tel,
                telescoping_targets=checked),prediction


if __name__=="__main__":
    out={"sarcoma":sarcoma()};archive={};t,r=chla()
    for name,tab,rna in [("CHLA",t,r)]:
        for steps in (1,2):
            for read in (False,True):
                q=score(tab,rna,steps,read)
                if q is None:continue
                key=f"{name}.{steps}.{'rna' if read else 'function'}"
                out[key],archive[key]=q
    Path("functional-state-predictions.json").write_text(json.dumps(archive))
    Path("functional-state.json").write_text(json.dumps(out,indent=2))
