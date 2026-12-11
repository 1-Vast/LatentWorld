"""Replay saved CHLA folds and diagnose state geometry on independent held lineages."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-7,atol=5e-9)


def split_rows(l,p,past):
    for pair in combinations(np.unique(l),2):
        held = np.isin(l,pair)
        for cyc in np.unique(p//2):
            avail = held & (p//2==cyc)
            valid = [t for t in np.unique(p[avail]) if np.count_nonzero(avail & (p==t))==2]
            te = np.flatnonzero(avail & np.isin(p,valid))
            safe = (p//2<cyc) if past else (p//2!=cyc)&((p-1)//2!=cyc)
            tr = np.flatnonzero(~held & safe)
            if len(te) and len(tr)>=4 and len(set(l[tr]))>=3 and set(p[te]%2)<=set(p[tr]%2):
                yield tr,te


def weights(groups):
    return np.array([1/(len(set(groups))*np.count_nonzero(groups==g)) for g in groups])


def features(z,p):
    return np.column_stack((z,p%2,p/10.,(p%2)[:,None]*z))


def affine(f,k,x):
    B = f[k+"_coef"]/f[k+"_scale"][:,None]
    return x@B + (f[k+"_bias"]-f[k+"_mean"]@B)


def evolve(f,k,x,p):
    # The four RK2 steps of each affine generator are powers of one augmented matrix.
    out = np.empty_like(x)
    n = x.shape[1]
    for t in set(p):
        probes = np.vstack((np.zeros(n),np.eye(n)))
        v = affine(f,k,features(probes,np.full(n+1,t)))
        g = np.zeros((n+1,n+1))
        g[:-1,:-1],g[-1,:-1] = v[1:]-v[0],v[0]
        step = np.eye(n+1)+g/4.+g@g/32.
        sel = p==t
        out[sel] = (np.column_stack((x[sel],np.ones(sel.sum())))@np.linalg.matrix_power(step,4))[:,:n]
    return out


def train_objective(f,field,X,Z,Y,p,w,pair,wp):
    v = Z-X
    scale = max(w@(v*v).mean(1),1e-6)
    sy = max(w@((Y-w@Y)**2).mean(1),1e-6)
    flow = 0.
    for a,b in zip(*np.polynomial.legendre.leggauss(3)):
        slope = affine(f,field,features(X+(.5+.5*a)*v,p))
        flow += b*.5*(w@((slope-v)**2).mean(1))/scale
    err = affine(f,"reader",features(evolve(f,field,X,p),p))-Y
    pairloss = 0.
    if len(pair):
        i,j = pair.T
        def variance(z):
            return wp@np.var(z[i]-z[j],axis=1)
        pairloss = variance(err)/max(variance(Y),.01*sy)
        centered = err-err.mean(1,keepdims=True)
        within = []
        for stage in set(p[i]):
            group = centered[p==stage]
            within.append(2*len(group)/(len(group)-1)*group.var(axis=0).mean())
        check(variance(err),np.mean(within))
    reg = .01*(np.mean(f[field+"_coef"]**2)+np.mean(f[field+"_bias"]**2))/scale
    return [flow,w@(err**2).mean(1)/sy,pairloss,reg]


def drugdiff(v):
    a,b = np.triu_indices(len(v),1)
    return v[a]-v[b]


def split_technical(reps,i,j):
    delta = drugdiff(reps[i]-reps[j])
    cross = (delta[:,0]*delta[:,1]+delta[:,0]*delta[:,2]+delta[:,1]*delta[:,2])/3
    observed = delta.mean(1)**2
    check(observed.mean()-cross.mean(),delta.var(1,ddof=1).mean()/3)
    return cross,observed


def correlation(x,y):
    if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12:
        return None
    return float(np.corrcoef(x,y)[0,1])


def geometry(rows):
    df = pd.DataFrame(rows)
    assert not df.duplicated(["stage","left","right"]).any()
    ans = {}
    for target in ("three_reading_energy","cross_reading_energy"):
        collection = {}
        for method in ("origin","plain_state","branch_state","plain_readout","branch_readout"):
            by = []
            for p,g in df[df.stage>0].groupby("stage"):
                x,y = (g[c].rank(method="average").to_numpy() for c in (method,target))
                rho = correlation(x,y)
                if rho is None:
                    continue
                # Strict sides of the median avoid assigning equal-distance pairs to opposite groups.
                near,far = x<np.median(x),x>np.median(x)
                delta = None
                if near.any() and far.any():
                    delta = float(g[target][far].mean()-g[target][near].mean())
                by.append(dict(stage=int(p),pairs=len(g),spearman=rho,
                               far_minus_near_measured_energy=delta))
            collection[method] = dict(by_stage=by,eligible_stages=len(by),
                equal_stage_spearman=float(np.mean([v["spearman"] for v in by])) if by else None,
                informative_pairs=sum(v["pairs"] for v in by))
        ans[target] = collection
    return dict(held_pair_stages=len(df),stage_zero_pairs=int((df.stage==0).sum()),
                grouping="Within actual stage, excluding shared WT; at least three pairs with varying ranks. No inferential p values.",
                measures=ans)


def technical(d,pairs):
    stages = d["phase"]
    # Every unique training pair is counted once, even if reused in many outer fits.
    cross,observed = [],[]
    for p in sorted({stages[i] for i,j in pairs}):
        values = [split_technical(d["replicates"],i,j) for i,j in sorted(pairs) if stages[i]==p]
        c,m = np.mean(values,axis=0)
        cross.append(c);observed.append(m)
    if not cross:
        return {"unique_training_pairs":0}
    c,m = np.mean(cross,axis=0),np.mean(observed,axis=0)
    n = len(d["action_id"])
    a,b = np.triu_indices(n,1)
    incident = {}
    for j,drug in enumerate(d["action_id"]):
        sel = (a==j)|(b==j)
        incident[str(drug)] = float(c[sel].mean()/m[sel].mean()) if m[sel].mean()>0 else None
    return dict(unique_training_pairs=len(pairs),stages=len(cross),drug_pairs=len(c),
                positive_cross_product_drug_pairs=int((c>0).sum()),observed_energy=float(m.mean()),
                same_drugpair_across_replicates=float(c.mean()),cross_over_observed=float(c.mean()/m.mean()),
                per_drugpair_cross_product_quantiles=np.quantile(c,[0,.25,.5,.75,1]).tolist(),
                cross_over_observed_by_drug_against_47_others=incident,
                common_reference="DMSO and STS shared within technical replicates; between-replicate agreement is descriptive.")


def audit(d,folder,past,ref):
    l,p = d["lineage"],d["phase"]
    X,Z = d["static_z"][d["start"]],d["static_z"][d["mid"]]
    raw = d["rna"][:,d["observed"]].astype(float)
    Y = d["replicates"].mean(2)
    folds = list(split_rows(l,p,past))
    files = sorted(folder.glob("fold_*.npz"))
    assert len(files)==len(folds)==ref["folds"]
    unique_train,geom,menu,follow,training = set(),[],[],[],[]
    index = {n:i for i,n in enumerate(d["samples"])}
    for file,(tr,te) in zip(files,folds):
        with np.load(file,allow_pickle=False) as archive:
            f = {k:archive[k] for k in archive.files}
        np.testing.assert_array_equal(f["train"],tr)
        np.testing.assert_array_equal(f["test"],te)
        assert not set(l[tr])&set(l[te]) and not set(p[tr]//2)&set(p[te]//2)
        assert not set(d["mid"][te])&set(np.r_[d["start"][tr],d["mid"][tr]])
        check(f["truth"],Y[te]);check(f["truth_minus_dmso"],Y[te]-1)
        check(f["origin_z"],X[te]);check(f["actual_mid_z"],Z[te]);check(f["replicates"],d["replicates"][te])
        genes = d["genes"][d["observed"]]
        marker = np.array([np.flatnonzero(genes==g).item() for g in f["panel_gene"]])
        w = weights(l[tr])
        residual = raw[d["mid"][tr]].copy()
        groups = sorted(set(p[tr]))
        for stage in groups:
            sel = p[tr]==stage
            residual[sel] -= np.average(residual[sel],axis=0,weights=w[sel])
        symbol = d["symbols"][d["observed"]]
        eligible = np.flatnonzero(~np.char.startswith(symbol.astype(str),"MT-"))
        marker_rank = np.argsort(-(w@residual**2)[eligible],kind="stable")
        np.testing.assert_array_equal(marker,eligible[marker_rank[:8]])
        measured = raw[np.ix_(d["mid"][te],marker)]
        check(measured,f["panel_measured"])
        blocks = [list(combinations(tr[p[tr]==s],2)) for s in groups]
        blocks = [b for b in blocks if b]
        pairs = [u for b in blocks for u in b]
        unique_train.update(pairs)
        ip = np.array([[np.flatnonzero(tr==r).item() for r in pair] for pair in pairs],int).reshape(-1,2)
        wp = np.array([1./len(blocks)/len(b) for b in blocks for _ in b])
        np.testing.assert_array_equal(f["train_pair_rows"],tr[ip]);check(wp,f["train_pair_weights"])
        train_args=(X[tr],Z[tr],Y[tr],p[tr],w,ip,wp)
        loss = train_objective(f,"initial",*train_args)
        donor = np.array([np.flatnonzero((p[te]==p[r])&(l[te]!=l[r])).item() for r in te])
        np.testing.assert_array_equal(te[donor],f["donor"])
        ids = np.array([index.get(("ec" if (p[r]+1)%2 else "vdc")+str((p[r]+1)//2+1)+"."+str(l[r]),-1)
                        for r in te])
        eligible = np.flatnonzero(ids>=0)
        nxt = ids[eligible]
        np.testing.assert_array_equal(f["future_sample"],nxt);np.testing.assert_array_equal(f["future_rows"],te[eligible])
        assert not set(nxt)&set(np.r_[d["start"][tr],d["mid"][tr]])
        check(f["future_truth_rna"],raw[nxt])
        if len(nxt):
            check(f["change_truth"],raw[nxt]-raw[d["mid"][te[eligible]]])
        for tag in ("plain","branch"):
            field = tag+"_field"
            check(loss,f[tag+"_trace"][0])
            initial,final = loss[2],train_objective(f,field,*train_args)[2]
            training.append((tag,float(initial),float(final)))
            open_z = evolve(f,field,X[te],p[te])
            forecast = affine(f,"rna_reader",open_z)[:,marker]
            check(forecast,f[tag+"_forecast_panel"])
            def update(v):
                return open_z + (v-forecast)@(f[tag+"_gain_coef"]/f[tag+"_gain_scale"][:,None])
            states = {"open":open_z,"skip":X[te],"swap":X[te]+open_z[donor]-X[te][donor],
                      "restart":Z[te],"update":update(measured),"swap_obs":update(measured[donor])}
            for suffix,state in states.items():
                name = tag+"_"+suffix
                check(state,f[name+"_z"])
                check(affine(f,"reader",features(state,p[te])),f[name])
                if len(nxt):
                    znext = evolve(f,field,state[eligible],p[te[eligible]]+1)
                    val = affine(f,"rna_reader",znext)
                    check(znext,f["future_"+name+"_z"]);check(val,f["future_"+name+"_rna"])
                    check(val-affine(f,"rna_reader",state[eligible]),f["change_"+name])
        for s in sorted(set(p[te])):
            a,b = sorted(np.flatnonzero(p[te]==s),key=lambda k:l[te[k]])
            i,j = te[[a,b]]
            c,m = split_technical(d["replicates"],i,j)
            rec = dict(stage=int(s),left=int(l[i]),right=int(l[j]),cross_reading_energy=c.mean(),
                       three_reading_energy=m.mean(),origin=np.mean((X[i]-X[j])**2))
            for tag in ("plain","branch"):
                states,pred = f[tag+"_open_z"],f[tag+"_open"]
                rec[tag+"_state"] = np.mean((states[a]-states[b])**2)
                rec[tag+"_readout"] = np.mean(drugdiff(pred[a]-pred[b])**2)
            geom.append(rec)
            for name in ref["scores"]:
                err = (f[name][a]-f[name][b])-(Y[i]-Y[j])
                energy = np.mean(drugdiff(err)**2)
                for r in (i,j):
                    menu.append((name,int(l[r]),int(s),energy))
        for key in ref["future_rna_rmse"]:
            if key in f:
                truth = f["change_truth"] if key.startswith("change_") else raw[nxt]
                for r,e in zip(te[eligible],np.mean((truth-f[key])**2,axis=1)):
                    follow.append((key,int(l[r]),int(p[r]),e))
    def aggregate(rows):
        frame = pd.DataFrame(rows,columns=["method","lineage","phase","loss"])
        byunit = frame.groupby(["method","lineage","phase"]).loss.mean()
        return np.sqrt(byunit.groupby(["method","lineage"]).mean().groupby("method").mean()).to_dict()
    actual = aggregate(menu)
    for k,v in actual.items():
        check(v,ref["scores"][k]["lineage_by_action_rmse"])
    if follow:
        for k,v in aggregate(follow).items():
            check(v,ref["future_rna_rmse"][k])
    return dict(folds=len(files),menu_methods=len(actual),future_methods=len(ref["future_rna_rmse"]),
                verified_interaction_rmse={k:actual[k] for k in ("plain_open","branch_open","direct_branch","common")},
                mean_train_constraint_by_fitted_field={k:np.mean([v[1:] for v in training if v[0]==k],0).tolist()
                                                       for k in ("plain","branch")},
                train_technical_agreement=technical(d,unique_train),held_geometry=geometry(geom))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("panel","run"):
        ap.add_argument("--"+name,type=Path,required=True)
    a = ap.parse_args()
    ref = json.loads((a.run/"summary.json").read_text())
    assert sha256(a.panel.read_bytes()).hexdigest()==ref["panel_sha256"]
    with np.load(a.panel,allow_pickle=False) as data:
        d = {k:data[k] for k in data.files}
    report = {"scope":"Independent algebraic replay and held lineage/period reconstruction; no optimizer rerun. Geometry uses test responses only for post-fit diagnostics. The constraint equals a reweighting of within-stage variances of action-centered prediction errors, which the audit checks for every field. It gives no direct supervision in the null space of the frozen reader.",
              "panel_sha256":ref["panel_sha256"], "verification_script_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    for tag,past in (("leave_lineages_and_cycle",False),("past_only",True)):
        report[tag] = audit(d,a.run/tag,past,ref[tag])
    (a.run/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
