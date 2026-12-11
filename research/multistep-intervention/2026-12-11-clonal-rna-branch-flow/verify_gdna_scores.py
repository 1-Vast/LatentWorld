"""Verify the gDNA experiment's held-clone row identities, RNA targets and reported scores."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd


STATES = ("prefix_0", "prefix_A", "prefix_AB", "gdna_0", "gdna_A", "gdna_AB",
          "swap_gdna_0", "swap_gdna_AB")
DIRECT = ("direct_gdna", "direct_gdna_A", "direct_gdna_AB")


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-8, atol=2e-9, equal_nan=True)


def affine(f, k, x):
    return f[k+"_y"] + ((x-f[k+"_x"])/f[k+"_scale"]) @ f[k+"_coef"]


def check_gdna(path, data):
    path = Path(path)
    lib, clones, genes, split, source, edges, triplets, normalized = data
    summary = json.loads((path/"summary.json").read_text(encoding="utf8"))
    records, clone_reads = [], {}
    scored_folds = sorted(set(split[source]))
    if {p.name for p in path.glob("fold_*.npz")} != {f"fold_{k}.npz" for k in scored_folds}:
        raise ValueError("Mismatch between RNA source folds and gDNA archives")
    for fold in scored_folds:
        with np.load(path/f"fold_{fold}.npz", allow_pickle=False) as archive:
            f = dict(archive)
        train = source[split[source]!=fold]
        test = source[(split[source]==fold) & np.isin(lib[source], lib[train])]
        for key,truth in (("fold",fold),("train_source",train),("test_source",test),
                          ("train_clone",clones[train]),("test_clone",clones[test])):
            np.testing.assert_array_equal(f[key],truth)
        groups, inv, multiplicity = np.unique(clones[train],return_counts=True,return_inverse=True)
        w = 1/(len(groups)*multiplicity[inv])
        ix = np.argsort(-np.asarray(normalized[train].T@w).ravel(), kind="stable")[:80]
        np.testing.assert_array_equal(ix, f["abundance_order"])
        np.testing.assert_array_equal(genes[ix[16:]], f["target_genes"])
        assay = normalized[:,ix].toarray()
        g = assay[:,16:]
        pos = {r:j for j,r in enumerate(test)}
        reads = f["reads"]
        assert len(reads)==len(test) and np.issubdtype(reads.dtype,np.integer) and (reads>=0).all()
        for c,n in zip(clones[test],reads):
            if clone_reads.setdefault(str(c),int(n))!=n:
                raise ValueError("One clone has inconsistent pretreatment reads")
        features = f["baseline_test_features"]
        np.testing.assert_array_equal(features[:,1], reads>0)
        equal(features[:,0], np.where(reads>0,np.log1p(1e6*reads/6000859),f["train_detected_log_cpm_mean"]))
        x = {"direct_gdna":features,
             "direct_gdna_A":np.column_stack((features,assay[test,:16:2])),
             "direct_gdna_AB":np.column_stack((features,assay[test,:16]))}
        donor = np.full(len(test), -1)
        for p in set(lib[test]):
            order = sorted(test[lib[test]==p],key=lambda r:sha256(str(clones[r]).encode()).digest())
            if len(order)>1:
                for j,r in enumerate(order):
                    donor[pos[r]]=order[j-1]
        np.testing.assert_array_equal(donor,f["donor"])
        def add(metric,route,method,rows,pred,truth):
            if pred.shape!=truth.shape or pred.shape!=(len(rows),len(ix)-16):
                raise ValueError(f"RNA prediction shape for {metric}/{route}/{method}")
            valid = np.isfinite(pred).all(1)
            if "swap" in method:
                np.testing.assert_array_equal(valid, [donor[pos[r]]>=0 for r in rows])
            else:
                assert valid.all()
            for r,q,y in zip(rows[valid],pred[valid],truth[valid]):
                records.append((fold,metric,route,method,str(clones[r]),int(reads[pos[r]]),float(np.mean((q-y)**2))))

        for p in set(lib[test]):
            mask = lib[test]==p
            for name in STATES:
                add("midpoint",p,name,test[mask],f[name+"_cut_rna"][mask],g[test[mask]])
        by_route = {}
        for route,rows in edges.items():
            train_rows = rows[split[rows[:,0]]!=fold]
            if len(train_rows)<2:
                assert route+"_source_endpoint" not in f
                continue
            te = rows[np.isin(rows[:,0],test)]
            np.testing.assert_array_equal(te,f[route+"_source_endpoint"])
            src,end = te.T
            st,et = train_rows.T
            actual, change = g[end], g[end]-g[src]
            equal(f[route+"_truth"],actual)
            equal(f[route+"_true_change"],change)
            j = np.array([pos[r] for r in src],int)
            estimated = {}
            by_route[route] = ({r:i for i,r in enumerate(src)},estimated)
            for name in (*STATES,"common","direct_A","direct_AB",*DIRECT):
                key = route+"_"+name
                q,d = f[key+"_endpoint"], f[key+"_change"]
                if name in STATES:
                    equal(d,q-f[name+"_cut_rna"][j])
                elif name=="common":
                    equal(q,np.broadcast_to(g[et].mean(0),q.shape))
                    equal(d,np.broadcast_to((g[et]-g[st]).mean(0),d.shape))
                elif name in DIRECT:
                    equal(np.column_stack((q,d)),affine(f,key,x[name][j]))
                estimated[name]=q
                add("endpoint",route,name,src,q,actual)
                add("change",route,name,src,d,change)
        for route,rows in triplets.items():
            left,right=route.split("__")
            tr=rows[split[rows[:,0]]!=fold]
            te=rows[np.isin(rows[:,0],test)]
            if len(tr)<2 or not len(te):
                assert route+"_paired_test" not in f
                continue
            np.testing.assert_array_equal(te,f[route+"_paired_test"])
            src,left_end,right_end=te.T
            truth=g[left_end]-g[right_end]
            equal(f[route+"_truth"],truth)
            a,ae=by_route[left]
            b,be=by_route[right]
            j=np.array([pos[r] for r in src],int)
            common=(g[tr[:,1]]-g[tr[:,2]]).mean(0)
            methods={"paired_common":np.broadcast_to(common,truth.shape),"zero_contrast":np.zeros_like(truth)}
            for name in DIRECT:
                methods["paired_"+name]=affine(f,route+"_paired_"+name,x[name][j])
            for name in ae:
                methods[name]=ae[name][[a[r] for r in src]]-be[name][[b[r] for r in src]]
            for name,v in methods.items():
                equal(f[route+"_"+name+"_branch"],v)
                add("branch",route,name,src,v,truth)
                # Explicit unordered within-fold clone pairs, then one mean for each participating clone.
                errors=[[] for _ in src]
                valid=np.flatnonzero(np.isfinite(v).all(1))
                for h,k in combinations(valid,2):
                    d=(v[h]-v[k])-(truth[h]-truth[k])
                    err=float(d@d/len(d))
                    errors[h].append(err)
                    errors[k].append(err)
                for r,es in zip(src,errors):
                    if es:
                        records.append((fold,"clone_by_branch",route,name,str(clones[r]),int(reads[pos[r]]),float(np.mean(es))))

    columns=["fold","metric","route","method","clone","reads","mse"]
    unit=pd.DataFrame(records,columns=columns)
    raw=pd.read_csv(path/"unit_losses.csv")
    keys=columns[:-1]
    assert not unit.duplicated(keys).any() and not raw.duplicated(keys).any()
    ours=unit.set_index(keys).mse.sort_index()
    theirs=raw.set_index(keys).mse.sort_index()
    pd.testing.assert_index_equal(ours.index,theirs.index)
    equal(ours,theirs)
    def compare(group,target):
        per=group.groupby(["clone","route"]).mse.mean()
        u=per.groupby("clone").mean()
        byroute=per.groupby("route").mean()
        equal(np.sqrt(u.mean()),target["equal_clone_rmse"])
        equal(np.sqrt(byroute.mean()),target["equal_route_rmse"])
        assert set(byroute.index)==set(target["by_route_rmse"])
        for r,t in byroute.items():
            equal(np.sqrt(t),target["by_route_rmse"][r])
        assert (len(u),len(per),group.loc[group.reads>0,"clone"].nunique())==(
            target["clones"],target["clone_routes"],target["baseline_detected_clones"])
    score_sets,match_sets={},{}
    for (metric,method),group in unit.groupby(["metric","method"]):
        compare(group,summary["scores"][metric][method])
        score_sets.setdefault(metric,set()).add(method)
    for metric,group in unit.groupby("metric"):
        for budget in ("0","AB"):
            methods=["prefix_"+budget,"gdna_"+budget,"swap_gdna_"+budget]
            if metric!="midpoint":
                methods.append("direct_gdna" if budget=="0" else "direct_gdna_AB")
            frame=group.set_index(["fold","route","clone","method"]).mse.unstack("method")
            if not all(m in frame for m in methods):
                continue
            shared=frame[methods].dropna().index
            ref=summary["matched"][metric][budget]
            assert set(ref)==(set(methods) if len(shared) else set())
            match_sets.setdefault(metric,set()).add(budget)
            if len(shared):
                pool=group.set_index(["fold","route","clone"]).loc[shared].reset_index()
                for name in methods:
                    compare(pool[pool.method==name],ref[name])
    assert score_sets=={k:set(v) for k,v in summary["scores"].items()}
    assert match_sets=={k:set(v) for k,v in summary["matched"].items()}
    assert summary["archival_clones"]==len(set(clones))
    return dict(folds=len(scored_folds), distinct_score_units=len(ours), metrics=sorted(score_sets),
                metric_method_summaries=sum(map(len,score_sets.values())),
                matched_budget_summaries=sum(map(len,match_sets.values())),
                max_abs_unit_mse_difference=float(np.max(np.abs(ours.to_numpy()-theirs.to_numpy()))),
                scope="Independent RNA targets, held row identities, frozen direct gDNA predictions, endpoint-derived branch differences, pair scores and macro summaries. Shared-field endpoints and frozen RNA-only direct outputs are scored from their saved predictions. Barcode sequencing and field parameter fitting are outside this check.")
