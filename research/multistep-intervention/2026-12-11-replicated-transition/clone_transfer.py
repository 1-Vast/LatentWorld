"""WM989. Test clone-replicated suffix contrasts on a held route and globally held clones."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


METHODS = ("replicated", "paired", "uniform", "endpoint", "shared")
BUDGETS = ("0", "A", "AB", "swap_A", "swap_B")


def fingerprint(path):
    with path.open("rb") as f:
        h = sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
        return h.hexdigest()


def balanced(labels):
    keys, rev, count = np.unique(labels, return_inverse=True, return_counts=True)
    return 1./(len(keys)*count[rev])


def slope(x, y, w):
    gram = x.T @ (w[:, None]*x)
    penalty = max(.1*np.trace(gram)/x.shape[1], 1e-8)
    return np.linalg.solve(gram+penalty*np.eye(x.shape[1]), x.T@(w[:, None]*y))


def cut_basis(raw, first, clones):
    levels = np.unique(first)
    assert len(levels) == 3
    means = np.stack([raw[first == p].mean(0) for p in levels])
    center = means[:, 16:].mean(0)
    axes = np.linalg.svd(means[:, 16:]-center, full_matrices=False)
    assert axes[1][1] > 1e-8
    group_axes = axes[2][:2].T
    residual = raw-means[np.searchsorted(levels, first)]
    rna = residual[:, 16:]
    orthogonal = rna-(rna@group_axes)@group_axes.T
    w = balanced(clones)
    singular = np.linalg.svd(np.sqrt(w[:, None])*orthogonal, full_matrices=False)
    if singular[1][4] < 1e-8:
        raise ValueError("Fewer than five independent within-prefix cut directions")
    individual = singular[2][:5].T
    basis = np.column_stack((group_axes, individual))
    np.testing.assert_allclose(basis.T@basis, np.eye(7), atol=1e-9)
    a, b = residual[:, :16:2], residual[:, 1:16:2]
    # Scale marker blocks by within-training root-mean-square, preserving zero prior innovation.
    sa, sb = np.sqrt(w@a**2), np.sqrt(w@b**2)
    sa[sa < 1e-7] = 1.
    sb[sb < 1e-7] = 1.
    a, b = a/sa, b/sb
    target = rna@individual
    am = slope(a, target, w)
    ab = slope(a, b, w)
    bm = slope(b-a@ab, target-a@am, w)
    return dict(levels=levels, means=means, center=center, basis=basis, scale_a=sa,
                scale_b=sb, gain_a=am, predict_b=ab, gain_b=bm)


def make_cuts(w, measured, first, donor):
    idx = np.searchsorted(w["levels"], first)
    means = w["means"][idx]
    context = (means[:, 16:]-w["center"])@w["basis"][:, :2]
    a = (measured[:, ::2]-means[:, :16:2])/w["scale_a"]
    b = (measured[:, 1::2]-means[:, 1:16:2])/w["scale_b"]
    da = a@w["gain_a"]
    db = (b-a@w["predict_b"])@w["gain_b"]
    swap_a, swap_b = np.full_like(da, np.nan), np.full_like(da, np.nan)
    valid = donor >= 0
    swap_a[valid] = da[donor[valid]]
    swap_b[valid] = da[valid]+db[donor[valid]]
    return {key: np.column_stack((context, v)) for key, v in (
        ("0", np.zeros_like(da)), ("A", da), ("AB", da+db), ("swap_A", swap_a), ("swap_B", swap_b))}


def centered_slope(x, y, route):
    xx, yy = x.copy(), y.copy()
    for r in np.unique(route):
        keep = route == r
        xx[keep] -= x[keep].mean(0)
        yy[keep] -= y[keep].mean(0)
    return slope(xx, yy, balanced(route))


def transfer(w, z, y, rs, route, clone, half):
    prefix = np.array([r.split("to")[0] for r in route])
    suffix = np.array([r.split("to")[1] for r in route])
    levels = w["levels"]
    templates, independent = [], []
    for action in levels:
        ix = np.flatnonzero(suffix == action)
        if not len(ix):
            templates.append(np.full((3,7),np.nan))
            independent.append(np.full((5,7),np.nan))
            continue
        # Equal vote per available route; no unseen prefix/suffix intercept.
        q = balanced(route[ix])
        a, b = z[ix, :2], y[ix]
        carry = np.eye(2, 7)
        ca, cb = q@a, q@(b-a@carry)
        matrix = slope(a-ca, b-a@carry-cb, q)+carry
        templates.append(np.vstack([q@b-ca@matrix, matrix]))
        independent.append(centered_slope(z[ix, 2:], y[ix], route[ix]))
    shared = centered_slope(z[:, 2:], y, route)
    contexts, counts, visible = [], [], []
    graph = np.eye(3, dtype=bool)
    for p in levels:
        for a, b in combinations(range(3), 2):
            left = {int(rs[i]): i for i in np.flatnonzero((prefix == p) & (suffix == levels[a]))}
            right = {int(rs[i]): i for i in np.flatnonzero((prefix == p) & (suffix == levels[b]))}
            keys = sorted(left.keys() & right.keys())
            if not keys:
                continue
            i, j = np.array([left[s] for s in keys]), np.array([right[s] for s in keys])
            assert np.array_equal(rs[i], rs[j]) and np.array_equal(clone[i], clone[j])
            np.testing.assert_array_equal(z[i],z[j])
            assert len(set(clone[i])) == len(keys)
            h = half[i]
            n = [int(sum(h == k)) for k in range(2)]
            counts.append([np.searchsorted(levels,p), a,b,*n])
            if min(n) >= 2:
                contexts.append((a, b, z[i, 2:], y[i]-y[j], h))
                visible.extend([[int(first), int(second), int(part)] for first,second,part in zip(i,j,h)])
                graph[a,b] = graph[b,a] = True
    support = graph.copy()
    for i in range(3):
        support |= support[:, i, None] & support[None, i, :]

    def pair_map(subset):
        xx, yy, ww = [], [], []
        for a,b,x,target,h in contexts:
            mask = np.ones(len(h), bool) if subset is None else h == subset
            dx = x[mask]-x[mask].mean(0)
            dy = target[mask]-target[mask].mean(0)
            block = np.zeros((len(dx), 3, 5))
            block[:, a], block[:, b] = dx, -dx
            xx.append(block.reshape(-1, 15)); yy.append(dy)
            ww.extend([1./(len(dx)*len(contexts))]*len(dx))
        if not xx:
            return np.zeros((3,5,7))
        return slope(np.concatenate(xx), np.concatenate(yy), np.array(ww)).reshape(3,5,7)
    h0, h1, both = pair_map(0), pair_map(1), pair_map(None)
    inner = (h0*h1).sum(2)
    power = ((h0*h0+h1*h1)/2).sum(2)
    gate = np.divide(inner,power,out=np.zeros_like(inner),where=power>1e-15).clip(0.,1.)
    return dict(template=np.stack(templates), endpoint=np.stack(independent), shared=shared,
                half0=h0, half1=h1, both=both, inner=inner, power=power, gate=gate,
                support=support, context_counts=np.array(counts, int).reshape(-1,5),
                paired_edge_indices=np.array(visible, int).reshape(-1,3))


def advance(cut, a, law, name):
    if name == "endpoint":
        operator = law["endpoint"][a]
    else:
        multiplier = {"shared":0., "paired":1., "uniform":law["gate"][a].mean(),
                      "replicated":law["gate"][a,:,None]}[name]
        operator = law["shared"]+multiplier*law["both"][a]
    return law["template"][a,0] + cut[:,:2]@law["template"][a,1:] + cut[:,2:]@operator


def fold(f, x, lib, clone, folds, k, held, destination, records):
    tr, te = f["train_source"], f["test_source"]
    rs, re, rt = f["train_start_rows"], f["train_target_rows"], f["train_route"]
    assert str(f["held_route"]) == held and held not in rt and not np.any(lib[re]==held)
    assert (folds[tr]!=k).all() and (folds[te]==k).all() and np.isin(rs,tr).all()
    assert np.array_equal(lib[re],rt) and np.array_equal(clone[rs],clone[re])
    np.testing.assert_array_equal(lib[rs],np.array([r.split("to")[0] for r in rt]))
    assert not set(clone[te]) & set(clone[np.r_[tr,re]])
    panel = f["panel_index"]
    rank = np.argsort(-np.asarray(x[tr].T@balanced(clone[tr])).ravel(),kind="stable")[:80]
    np.testing.assert_array_equal(rank,panel)
    raw = x[tr][:,panel].toarray()
    w = cut_basis(raw,lib[tr],clone[tr])
    pos = {r:i for i,r in enumerate(tr)}
    loc = np.array([pos[r] for r in rs])
    ref = w["means"][np.searchsorted(w["levels"],lib[tr]),16:]
    training_cache = np.column_stack(((ref-w["center"])@w["basis"][:,:2],
                                      (raw[:,16:]-ref)@w["basis"][:,2:]))
    z = training_cache[loc]
    y = (x[re][:,panel[16:]].toarray()-w["center"])@w["basis"]
    split = sorted(set(clone[tr]),key=lambda c:sha256(("replicated:"+c).encode()).digest())
    block = {name:i%2 for i,name in enumerate(split)}
    half = np.array([block[c] for c in clone[rs]])
    assert not set(clone[rs[half==0]]) & set(clone[rs[half==1]])
    law = transfer(w,z,y,rs,rt,clone[rs],half)
    # Check U and ratio without reusing the dot-product formulas.
    np.testing.assert_allclose(law["power"]-law["inner"],
        .5*np.square(law["half0"]-law["half1"]).sum(2),atol=1e-9)
    measured = x[te][:,panel[:16]].toarray()
    donor = f["donor_index"]
    ok = donor >= 0
    assert np.all(lib[te[ok]]==lib[te[donor[ok]]]) and np.all(clone[te[ok]]!=clone[te[donor[ok]]])
    cuts = make_cuts(w,measured,lib[te],donor)
    out = dict(**w,**law,held=np.array(held),fold=k,train_source=tr,test_source=te,train_start=rs,
               train_end=re,route=rt,half=half,train_clone=clone[rs],targets=f["targets"],
               panel=panel,donor=donor,observed_panel=measured,test_clone=clone[te],test_prefix=lib[te])
    out.update({"cut_"+key:value for key,value in cuts.items()})
    out["contrast_sources"] = rs[law["paired_edge_indices"][:,:2]]
    out["contrast_targets"] = re[law["paired_edge_indices"][:,:2]]
    assert held not in lib[out["contrast_targets"]]
    by_src = {s:i for i,s in enumerate(te)}
    predictions = {}

    def add(kind, context, method, ids, error):
        for c,err in zip(ids,np.square(error).mean(1)):
            if np.isfinite(err):
                records.append((held,k,kind,context,method,str(c),float(err)))

    for key in sorted(t for t in f.files if t.endswith("_test") and "__" not in t):
        route = key[:-5]
        ss, ee = f[key].T
        ids = np.array([by_src[i] for i in ss],int)
        a = np.searchsorted(w["levels"],route.split("to")[1])
        assert np.isfinite(law["template"][a]).all()
        assert np.array_equal(clone[ss],clone[ee]) and (lib[ee]==route).all()
        truth = x[ee][:,panel[16:]].toarray()
        change = truth-x[ss][:,panel[16:]].toarray()
        np.testing.assert_allclose(truth,f[route+"_truth"])
        np.testing.assert_allclose(change,f[route+"_actual_change"])
        out[key],out[route+"_truth"],out[route+"_delta"] = f[key],truth,change
        pred = {}
        for budget, cache in cuts.items():
            cut = cache[ids]
            for name in METHODS:
                tag = name+"_"+budget
                end = advance(cut,a,law,name)
                endpoint = w["center"]+end@w["basis"].T
                delta = (end-cut)@w["basis"].T
                pred[tag] = endpoint
                out[route+"_"+tag+"_z"] = end
                out[route+"_"+tag] = endpoint
                if route==held:
                    add("endpoint",route,tag,clone[ss],endpoint-truth)
                    add("change",route,tag,clone[ss],delta-change)
        for budget in ("0","A","AB"):
            for name in ("direct","branch","plain"):
                tag = name+"_"+budget
                pred[tag] = f[route+"_"+tag+"_endpoint"]
                if route==held:
                    add("endpoint",route,tag,clone[ss],pred[tag]-truth)
                    add("change",route,tag,clone[ss],f[route+"_"+tag+"_change"]-change)
        if route==held:
            add("change",route,"zero",clone[ss],-change)
        predictions[route] = {r:i for i,r in enumerate(ss)},pred
    support_rows = []
    for key in sorted(t for t in f.files if t.endswith("_test") and "__" in t):
        pair = key[:-5]; left,right = pair.split("__")
        assert held in (left,right)
        a,b = [np.searchsorted(w["levels"],r.split("to")[1]) for r in (left,right)]
        ss,ea,eb = f[key].T
        if not len(ss):
            continue
        support_rows.append(dict(pair=pair,expected=len(ss),supported=bool(law["support"][a,b])))
        if not law["support"][a,b]:
            continue
        assert np.array_equal(clone[ss],clone[ea]) and np.array_equal(clone[ss],clone[eb])
        truth = x[ea][:,panel[16:]].toarray()-x[eb][:,panel[16:]].toarray()
        np.testing.assert_allclose(truth,f[pair+"_truth"])
        out[key],out[pair+"_truth"] = f[key],truth
        i1,p1 = predictions[left]; i2,p2 = predictions[right]
        i = [i1[s] for s in ss]; j = [i2[s] for s in ss]
        contrasts = {tag:v[i]-p2[tag][j] for tag,v in p1.items()}
        contrasts["zero"] = np.zeros_like(truth)
        for tag,v in contrasts.items():
            out[pair+"_"+tag] = v
            error = v-truth
            add("branch",pair,tag,clone[ss],error)
            for u,vv in combinations(range(len(ss)),2):
                d = error[u]-error[vv]
                add("clone_by_branch",pair,tag,clone[ss[[u,vv]]],np.stack([d,d]))
        # With the same cut, tying the clone map makes the individual double difference identically zero.
        tied = contrasts["shared_AB"]
        np.testing.assert_allclose(tied,np.broadcast_to(tied[0],tied.shape),atol=1e-9)
    np.savez_compressed(destination,**out)
    by_action={}
    for a,name in enumerate(w["levels"]):
        power=float(law["power"][a].sum())
        by_action[str(name)]=dict(signed_alignment=float(law["inner"][a].sum()/power) if power>1e-15 else None,
            row_gates=law["gate"][a].tolist(),two_half_mean_squared_norm=power,
            connected_actions=w["levels"][law["support"][a]].tolist())
    return dict(held=held,fold=k,half_clones=[len(set(clone[rs[half==i]])) for i in range(2)],
                positive_rows=int((law["gate"]>0).sum()),mean_gate=float(law["gate"].mean()),
                replicated_response_by_action=by_action,
                half_context_counts=law["context_counts"].tolist(),contexts=support_rows)


def summarize(df):
    result = {}
    for (metric,method), group in df.groupby(["metric","method"]):
        g = group.groupby(["held","context","clone"]).mse.mean().groupby(["context","clone"]).mean()
        result.setdefault(metric,{})[method] = dict(clone_rmse=float(np.sqrt(g.groupby("clone").mean().mean())),
            context_rmse=float(np.sqrt(g.groupby("context").mean().mean())), clones=int(g.index.get_level_values("clone").nunique()),
            clone_contexts=len(g),by_context={str(k):float(np.sqrt(v)) for k,v in g.groupby("context").mean().items()})
    return result


def matched_swaps(frame):
    key=["held","fold","context","clone"]
    ds={}
    for metric in ("endpoint","change","branch","clone_by_branch"):
        data=frame[frame.metric==metric]
        for budget in ("A","B"):
            own="replicated_"+("AB" if budget=="B" else "A")
            swap="replicated_swap_"+budget
            table=data[data.method.isin([own,swap])].groupby(key+["method"]).mse.mean().unstack("method")
            if own not in table or swap not in table:continue
            joint=table[[own,swap]].dropna()
            if not len(joint):continue
            paired=joint.groupby(["context","clone"]).mean().groupby("clone").mean()
            ds[metric+"_"+budget]=dict(clones=len(paired),clone_contexts=len(joint.groupby(["context","clone"])),
                own=float(np.sqrt(paired[own].mean())),swapped=float(np.sqrt(paired[swap].mean())))
    return ds


def nested_controls(frame, root, hashes):
    if not root.is_dir():
        return frame,False
    assert json.loads((root/"summary.json").read_text())["input_sha256"]==hashes
    old=pd.read_csv(root/"unit_losses.csv",dtype={"clone":str}).rename(columns={"route":"context"})
    key=["held","fold","metric","context","clone"]
    allowed=frame[frame.method=="direct_AB"].groupby(key).size()
    parts=[frame]
    for budget in ("0","A","AB"):
        for selection in ("matched_objective","branch"):
            names="direct_"+budget+"_select_"+(old.metric if selection=="matched_objective" else "branch")
            rows=old[old.method==names].merge(allowed.rename("coverage").reset_index()[key],on=key)
            assert rows.groupby(key).size().sort_index().equals(allowed.sort_index())
            rows["method"]="nested_"+budget+"_"+selection
            parts.append(rows[frame.columns])
    return pd.concat(parts,ignore_index=True),True


def verify(args, counts, lib, clone, folds, routes):
    """Independent augmented least-squares checks and score replay from archived arrays."""
    records=[]; fit_checks=0; branch_checks=0
    for held in routes:
        for k in range(5):
            with np.load(args.out/held/f"fold_{k}.npz") as g:
                targets=g["panel"][16:]
                rs,re,rt=g["train_start"],g["train_end"],g["route"]
                te=g["test_source"]
                assert (folds[np.r_[rs,re]]!=k).all() and (folds[te]==k).all()
                assert held not in set(lib[re]) and np.array_equal(lib[re],rt)
                ix=g["paired_edge_indices"]
                np.testing.assert_array_equal(rs[ix[:,:2]],g["contrast_sources"])
                np.testing.assert_array_equal(re[ix[:,:2]],g["contrast_targets"])
                np.testing.assert_array_equal(g["half"][ix[:,0]],ix[:,2])
                assert np.array_equal(rs[ix[:,0]],rs[ix[:,1]]) and not set(clone[rs[g["half"]==0]])&set(clone[rs[g["half"]==1]])
                d,mu,levels=g["basis"],g["center"],g["levels"]
                ref=g["means"][np.searchsorted(levels,lib[rs]),16:]
                start=(counts[rs][:,targets].toarray()-ref)@d[:,2:]
                ends=(counts[re][:,targets].toarray()-mu)@d
                first,second=ix[:,0],ix[:,1]
                contexts=np.array([rt[i]+"__"+rt[j] for i,j in zip(first,second)])
                for side,name in ((0,"half0"),(1,"half1"),(2,"both")):
                    xx=[];yy=[]
                    for context in np.unique(contexts):
                        used=(contexts==context)&((ix[:,2]==side) if side<2 else True)
                        i,j=first[used],second[used]
                        a,b=[np.searchsorted(levels,r.split("to")[1]) for r in context.split("__")]
                        x=start[i]-start[i].mean(0)
                        response=ends[i]-ends[j]
                        scale=np.sqrt(len(i)*len(np.unique(contexts)))
                        design=np.zeros((len(i),3,5))
                        design[:,a]=x/scale;design[:,b]=-x/scale
                        xx.append(design.reshape(-1,15));yy.append((response-response.mean(0))/scale)
                    if xx:
                        x=np.concatenate(xx);y=np.concatenate(yy)
                        ridge=max(.1*(x*x).sum()/15,1e-8)
                        value=np.linalg.lstsq(np.vstack([x,np.sqrt(ridge)*np.eye(15)]),
                            np.vstack([y,np.zeros((15,7))]),rcond=None)[0].reshape(3,5,7)
                    else:
                        value=np.zeros((3,5,7))
                    np.testing.assert_allclose(value,g[name],atol=1e-8)
                    fit_checks+=1
                h0,h1=g["half0"],g["half1"]
                power=(np.square(h0)+np.square(h1)).sum(2)
                dot=2*(h0*h1).sum(2)
                multiplier=np.divide(dot,power,out=np.zeros_like(dot),where=power>2e-15).clip(0.,1.)
                np.testing.assert_allclose(multiplier,g["gate"],atol=1e-11)
                idx=np.searchsorted(levels,lib[te])
                measured=counts[te][:,g["panel"][:16]].toarray()
                np.testing.assert_allclose(measured,g["observed_panel"])
                residual=measured-g["means"][idx,:16]
                a=residual[:,::2]/g["scale_a"]
                b=residual[:,1::2]/g["scale_b"]
                mem=a@g["gain_a"]+(b-a@g["predict_b"])@g["gain_b"]
                cache=np.column_stack(((g["means"][idx,16:]-mu)@d[:,:2],mem))
                np.testing.assert_allclose(cache,g["cut_AB"],atol=1e-9)
                positions={r:j for j,r in enumerate(te)}
                def replay(rs, action):
                    idx=np.array([positions[i] for i in rs],int)
                    operator=np.vstack((g["template"][action,1:],
                        g["shared"]+multiplier[action,:,None]*g["both"][action]))
                    return mu+(cache[idx]@operator+g["template"][action,0])@d.T
                for key in sorted(t for t in g.files if t.endswith("_test") and "__" in t):
                    pair=key[:-5]; r1,r2=pair.split("__")
                    a,b=[np.searchsorted(levels,r.split("to")[1]) for r in (r1,r2)]
                    assert g["support"][a,b] and held in (r1,r2)
                    s,i,j=g[key].T
                    truth=counts[i][:,targets].toarray()-counts[j][:,targets].toarray()
                    prediction=replay(s,a)-replay(s,b)
                    np.testing.assert_allclose(truth,g[pair+"_truth"],atol=1e-10)
                    np.testing.assert_allclose(prediction,g[pair+"_replicated_AB"],atol=1e-9)
                    err=prediction-truth
                    for c,v in zip(clone[s],(err**2).mean(1)):
                        records.append((held,k,"branch",pair,"replicated_AB",c,v))
                    for u,v in combinations(range(len(s)),2):
                        loss=np.square(err[u]-err[v]).mean()
                        for c in clone[s[[u,v]]]:records.append((held,k,"clone_by_branch",pair,"replicated_AB",c,loss))
                    branch_checks+=len(s)
    archived=pd.read_csv(args.out/"unit_losses.csv",dtype={"clone":str})
    archived=archived[(archived.method=="replicated_AB")&archived.metric.isin(["branch","clone_by_branch"])]
    keys=["held","fold","metric","context","method","clone"]
    rebuilt=pd.DataFrame(records,columns=keys+["mse"])
    a=archived.sort_values(keys+["mse"]);b=rebuilt.sort_values(keys+["mse"])
    assert np.array_equal(a[keys].to_numpy(),b[keys].to_numpy())
    np.testing.assert_allclose(a.mse,b.mse,atol=1e-10)
    report=json.loads((args.out/"summary.json").read_text())
    for metric,value in summarize(rebuilt).items():
        np.testing.assert_allclose(value["replicated_AB"]["clone_rmse"],
            report["scores"][metric]["replicated_AB"]["clone_rmse"],atol=1e-9)
    result=dict(passed=True,outer_fits=40,independent_ridge_replays=fit_checks,
                scored_clone_context_scenarios=branch_checks,primary_loss_rows=len(records),
                raw_group_and_count_sha256_verified=True)
    (args.out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")


def main(args):
    meta=json.loads((args.strict/"summary.json").read_text())
    for name in ("counts","groups"):
        assert fingerprint(getattr(args,name))==meta["raw_sha256"][name]
    groups=pd.read_csv(args.groups,sep="\t")
    lib,clone=groups.library.to_numpy(str),groups.clone.to_numpy(str)
    order=sorted(set(clone),key=lambda c:sha256(c.encode()).digest())
    block={c:i%5 for i,c in enumerate(order)}
    folds=np.array([block[c] for c in clone])
    counts=sparse.load_npz(args.counts).tocsr().astype(float)
    depth=np.asarray(counts.sum(1)).ravel()
    assert len(depth)==len(groups) and (depth>0).all()
    counts.data=np.log1p(counts.data*np.repeat(10000/depth,np.diff(counts.indptr)))
    held_routes=sorted(meta["each_held_route"])
    assert len(held_routes)==8 and args.strict.resolve()!=args.out.resolve()
    if args.verify_only:
        verify(args,counts,lib,clone,folds,held_routes)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]; diag=[]
    for held in held_routes:
        sub=args.out/held;sub.mkdir(exist_ok=True)
        for k in range(5):
            file=f"fold_{k}.npz"
            with np.load(args.strict/held/file,allow_pickle=False) as f:
                diag.append(fold(f,counts,lib,clone,folds,k,held,sub/file,records))
        print(held,flush=True)
    frame=pd.DataFrame(records,columns=["held","fold","metric","context","method","clone","mse"])
    frame,has_nested=nested_controls(frame,args.direct or args.strict.parent/"direct",meta["raw_sha256"])
    frame.to_csv(args.out/"unit_losses.csv",index=False)
    report=dict(held_routes=held_routes,clone_folds=5,training_unit="Distinct barcoded clones from one parent experiment. Sharing frozen cut-only coordinates conditions both clone-half estimates on the same measurement axes.",
                scope="One 28-day transition and one parent experiment. Original clone archive is conditional on retrospective detection among sister descendants. No untreated starting RNA, replicated parent library, intermediate observation of the second stage or three-action sequence.",
                primary="Equal-clone RMSE of clone-by-branch double differences at AB. One forbidden whole route, global held clones. Each opposite held-side scenario first averaged within clone and route pair.",
                budgets="0=prefix prior; A=8 measured cut genes; AB adds eight innovation genes. RNA readout is disjoint 64 genes.",
                model="One two-dimensional prefix plus five-dimensional clone deviation state. A shared rank-seven RNA decoder for all suffixes; an affine 28-day state transition per suffix. The gate scales five rows of the paired contrast operator by positive cross-half alignment.",
                support="Training contrasts require two distinct clones per disjoint half, per prefix/suffix pair. Scored suffixes belong to a common connected comparison component. Endpoint and change use all archived held routes.",
                diagnostics=diag,scores=summarize(frame),matched_swaps=matched_swaps(frame),
                nested_direct_on_matched_rows=has_nested,script_sha256=fingerprint(Path(__file__)),
                parent_summary_sha256=fingerprint(args.strict/"summary.json"))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    verify(args,counts,lib,clone,folds,held_routes)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("strict","counts","groups","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--direct",type=Path,help="Historical nested-direct directory (default strict/../direct when available)")
    ap.add_argument("--verify-only",action="store_true")
    main(ap.parse_args())
