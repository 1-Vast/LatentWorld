"""WM989 shared ordered-bin transport on globally held clones and treatment routes."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import least_squares


def masses(x):
    c = x.reshape(-1, 2, 3)
    return np.diff(c, axis=2, prepend=0., append=1.)


def cumulative(p):
    return np.cumsum(p, axis=2)[:, :, :3].reshape(-1, 6)


def balance(groups):
    labels, ix, count = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (len(labels) * count[ix])


def generator(r):
    g = np.diag(r[:3], 1) + np.diag(r[3:], -1)
    return g - np.diag(g.sum(axis=1))


def fit_transport(x, y, routes):
    """One training vector per population. Rates have units of jumps per 28-day interval."""
    p = masses(x)
    w = balance(routes)
    qs, signed, costs, ranks, limits = [], [], [], [], []
    for j in range(2):
        observed = y[:, 3*j:3*j+3]

        def residual(r):
            fitted = np.cumsum(p[:, j] @ expm(generator(r)), axis=1)[:, :3]
            data = ((fitted-observed) * np.sqrt(w[:, None]/3)).ravel()
            return np.r_[data, np.sqrt(.002/6)*r]

        opt = least_squares(residual, np.full(6, .1), bounds=(0., 4.), max_nfev=250,
                            ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if not opt.success:
            raise RuntimeError(opt.message)
        qs.append(generator(opt.x))
        # Matched six directions and identical quadratic penalty, one unconstrained linear step.
        v = np.stack([np.cumsum(p[:,j] @ generator(e),axis=1)[:,:3] for e in np.eye(6)],axis=2)
        v = (v*np.sqrt(w[:,None,None]/3)).reshape(-1,6)
        delta = ((observed-x[:,3*j:3*j+3])*np.sqrt(w[:,None]/3)).ravel()
        coef = np.linalg.solve(v.T@v+(.002/6)*np.eye(6),v.T@delta)
        signed.append(np.eye(4)+generator(coef))
        costs.append(2*opt.cost)
        ranks.append(np.linalg.matrix_rank(p[:, j]))
        limits.append(int(np.sum(opt.x >= 4-1e-6)))
    qs = np.stack(qs)
    k = np.stack([expm(g) for g in qs])
    half = np.stack([expm(g*.5) for g in qs])
    np.testing.assert_allclose(half @ half, k, atol=1e-10)
    np.testing.assert_allclose(k.sum(-1), 1., atol=1e-10)
    if np.min(k) < -1e-10:
        raise ValueError("Negative transition probability")
    return qs, k, half, np.stack(signed), costs, ranks, limits


def apply_head(x, params, wm):
    mx, sd, my, coef = params
    return wm.isotonic(my + ((x-mx)/sd) @ coef)


def archive_head(saved, key, params):
    for name, value in zip(("mx", "sd", "my", "coef"), params):
        saved[key+"_"+name] = value


def fold(f, d, held, index, source, out, wm, change, losses):
    lib, clones, genes, n, _, raw, depth, members = source
    tr, te, rs, re = [f[key] for key in ("train_source", "test_source", "train_start", "train_end")]
    routes, levels, panel = f["route"], f["levels"], f["panel"]
    for left, right in ((tr,d["train_cut"]), (te,d["test_cut"]), (re,d["train_end"]),
                        (rs,d["train_start"]), (routes,d["train_route"]), (panel,d["panel"]),
                        (genes[panel[16:]],d["score_gene"]), (n,d["counts"]), (clones[te],f["test_clone"]),
                        (lib[te],f["test_prefix"]), (lib[re],routes), (clones[rs],clones[re])):
        np.testing.assert_array_equal(left, right)
    if str(f["held"]) != held or int(f["fold"]) != index or held in routes or not np.isin(rs,tr).all():
        raise ValueError("Invalid fold or training route")
    if set(clones[te]) & set(clones[np.r_[tr,re]]) or len(np.unique(panel)) != 80:
        raise ValueError("Leaked clone or overlapping panel genes")
    acts = np.array([r.split("to")[1] for r in routes])
    pop = d["empirical_cdf"]
    # Only these row subsets supply parameters. Holdout cut CDFs are never labels of the encoder.
    pos_tr = {g:i for i,g in enumerate(tr)}
    ix = np.array([pos_tr[g] for g in rs])
    pos_te = {g:i for i,g in enumerate(te)}
    prefix = np.searchsorted(levels, lib[te])
    prior = np.stack([pop[tr[lib[tr] == p]].mean(0) for p in levels])
    context = (f["means"][prefix,16:] - f["center"]) @ f["basis"][:,:2]
    np.testing.assert_allclose(context, f["cut_0"][:,:2])
    count16 = raw[:,panel[:16]].toarray()
    # Per-cell scoring features are used only by the disjoint training cut labels, evaluation
    # and the explicitly marked wide-observation comparator.
    sig = np.log1p(1.e4 * raw[:,panel[16:]].toarray() / depth[:,None])
    pcs = (sig-d["cell_center"]) @ d["axes"].T
    bits = (pcs[:,:,None] <= d["thresholds"]).reshape(-1,6)
    for ids in (tr, re):
        np.testing.assert_allclose(change.empirical([members[g] for g in ids],bits), pop[ids])
    saved = dict(held=held, fold=index, train_source=tr, train_start=rs, train_end=re, routes=routes,
                 test_source=te, clone=clones[te], prefix=lib[te], levels=levels, prior=prior,
                 panel=panel, score_gene=d["score_gene"], axes=d["axes"], thresholds=d["thresholds"],
                 cell_center=d["cell_center"], train_cut_cdf=pop[tr], train_end_cdf=pop[re],
                 donor=f["donor"], train_K=n[tr]//3, test_K=n[te]//3)
    # Ordinary rank-two flow. Frozen common linear CDF basis uses only training cut groups.
    cut_w = balance(lib[tr])
    rank_center = cut_w @ pop[tr]
    rank_basis = np.linalg.svd(np.sqrt(cut_w[:,None])*(pop[tr]-rank_center), full_matrices=False)[2][:2].T
    saved.update(rank_center=rank_center,rank_basis=rank_basis)
    kernels, signed, affine, ranks2, templates, additive = {}, {}, {}, {}, {}, {}
    for a, drug in enumerate(levels):
        sel = acts == drug
        if not sel.any():
            raise ValueError("No training route for suffix "+drug)
        x, y, r = pop[rs[sel]], pop[re[sel]], routes[sel]
        g, k, half, signed[a], loss, rank, at_bound = fit_transport(x,y,r)
        kernels[a] = k
        affine[a] = wm.ridge(x,y,r)
        w = balance(r)
        z0,z1 = (x-rank_center)@rank_basis,(y-rank_center)@rank_basis
        u,v = w@z0,w@z1
        variance = w @ ((z0-u)**2)
        rho = np.clip((w@((z0-u)*(z1-v))+.002)/(variance+.002), np.exp(-4.),1.)
        ranks2[a] = (rho,v-rho*u)
        templates[a] = w @ y
        additive[a] = w @ (y-x)
        tag = f"a{a}_"
        saved.update({tag+"generator":g, tag+"kernel":k, tag+"half_kernel":half, tag+"loss":loss,
                      tag+"input_rank":rank, tag+"upper_bounds":at_bound, tag+"template":templates[a],
                      tag+"additive":additive[a],tag+"rank2_rho":rho,tag+"rank2_shift":v-rho*u,
                      tag+"signed":signed[a]})
        archive_head(saved,tag+"affine",affine[a])

    # Share one fixed encoder across rotations. Each training group has exactly three equally
    # weighted examples, each using two blocks as input and the disjoint third block as target.
    tx = {8:[],16:[]}
    ty, tp = [], []
    dx = {8:[],16:[]}
    dy, dr = [], []
    for rot in range(3):
        inp, score, count = change.partitions(tr,members,rot)
        measured = change.marker_halves(inp,count16,depth)
        ok, okedge = count > 0, count[ix] > 0
        ty.append(change.empirical(score,bits)[ok])
        tp.append(lib[tr][ok])
        dy.append(pop[re[okedge]])
        dr.append(routes[okedge])
        for budget in (8,16):
            tx[budget].append(change.cut_features(f,measured[ok],count[ok],lib[tr][ok],budget))
            design = wm.features(f,measured[ix[okedge]],count[ix[okedge]],lib[rs][okedge],acts[okedge],budget)
            dx[budget].append(design)
    heads = {b:wm.ridge(np.concatenate(x),np.concatenate(ty),np.concatenate(tp)) for b,x in tx.items()}
    direct = {b:wm.ridge(np.concatenate(x),np.concatenate(dy),np.concatenate(dr)) for b,x in dx.items()}
    no_marker = np.column_stack([np.eye(len(levels))[np.searchsorted(levels,key)] for key in (lib[rs],acts)])
    direct[0] = wm.ridge(no_marker,pop[re],routes)
    for heads_, tag in ((heads,"cut"),(direct,"rawdirect")):
        for b, pars in heads_.items():
            archive_head(saved,tag+str(b),pars)
    donor = f["donor"]
    valid_donor = donor >= 0
    safe = np.maximum(donor,0)
    if np.any(lib[te[safe[valid_donor]]] != lib[te[valid_donor]]) or np.any(clones[te[safe[valid_donor]]] == clones[te[valid_donor]]):
        raise ValueError("Exchange must stay within prefix and cross clone identity")
    strict = f[held+"_test"]
    pairs = [key[:-5] for key in f.files if key.endswith("_test") and "__" in key and held in key[:-5].split("__")]
    held_ends = np.unique(np.concatenate([strict[:,1]] + [f[key+"_test"][:,1:].ravel() for key in pairs]))
    np.testing.assert_allclose(change.empirical([members[g] for g in held_ends],bits),pop[held_ends])
    saved["eligible_marker_train_edges"] = n[rs] >= 3
    def emit(rot, metric, ctx, model, src, value, other=-1):
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite prediction on eligible support: "+model+" "+ctx)
        mse = float(np.mean(value**2))
        for j in ([src] if other < 0 else [src,other]):
            losses.append((held,index,rot,metric,ctx,model,int(src),int(other),str(clones[j]),mse))

    for rot in range(3):
        key = f"r{rot}_"
        inp, score, count = change.partitions(te,members,rot)
        observed = change.marker_halves(inp,count16,depth)
        km = np.where(valid_donor,np.minimum(count,count[safe]),0)
        def matched(indices):
            return change.marker_halves([(inp[j][0][:k],inp[j][1][:k]) for j,k in zip(indices,km)],count16,depth)
        own_matched, donor_matched = matched(np.arange(len(te))), matched(safe)
        def encode(m,k,b):
            return apply_head(change.cut_features(f,m,k,lib[te],b),heads[b],wm)
        truth_cut = change.empirical(score,bits)
        wide = change.empirical([np.concatenate(p) for p in inp],bits)
        states = {"0":prior[prefix].copy(), "8":encode(observed,count,8), "16":encode(observed,count,16), "wide":wide}
        for b in (8,16):
            # Both marked controls retain own prefix; raw features differ only in the clone's markers.
            states[str(b)+"_matched"] = encode(own_matched,km,b)
            states[str(b)+"_swap"] = encode(donor_matched,km,b)
        legacy_delta = wm.split_updates(f,observed,lib[te]).mean(1)
        legacy_z = {"0":np.zeros_like(legacy_delta[:,0]),"8":legacy_delta[:,0],"16":legacy_delta.sum(1)}
        cuts, ends = {}, {}
        for label, state in states.items():
            modelset = ("kernel",) if "_" in label else ("kernel","signed","affine","add","template","persist","rank2")
            for model in modelset:
                name = model+"_"+label
                cuts[name] = state
                ops = []
                for a in range(len(levels)):
                    if model=="kernel":
                        v = cumulative(np.einsum("nai,aij->naj",masses(state),kernels[a]))
                    elif model=="signed":
                        v = wm.isotonic(cumulative(np.einsum("nai,aij->naj",masses(state),signed[a])))
                    elif model=="affine":
                        v = apply_head(state,affine[a],wm)
                    elif model=="rank2":
                        rho,shift = ranks2[a]
                        z = (state-rank_center) @ rank_basis
                        v = wm.isotonic(rank_center+(z*rho+shift)@rank_basis.T)
                    elif model=="add":
                        v = wm.isotonic(state+additive[a])
                    elif model=="template":
                        v = np.broadcast_to(templates[a],state.shape).copy()
                    else:
                        v = state
                    ops.append(v)
                if model=="rank2":
                    cuts[name] = wm.isotonic(rank_center+(state-rank_center)@rank_basis@rank_basis.T)
                ends[name] = np.stack(ops,axis=1)
        for b, model in direct.items():
            name = "rawdirect_"+str(b)
            cuts[name] = states[str(b)]
            ops = []
            for a, drug in enumerate(levels):
                dest = np.repeat(drug,len(te))
                if b:
                    design = wm.features(f,observed,count,lib[te],dest,b)
                else:
                    design = np.column_stack((np.eye(len(levels))[prefix],np.eye(len(levels))[np.repeat(a,len(te))]))
                ops.append(apply_head(design,model,wm))
            ends[name] = np.stack(ops,axis=1)
        for label, z in legacy_z.items():
            name = "historical_scalar_"+label
            cuts[name] = wm.isotonic(d["bias"]+np.column_stack((context,z))@d["reader"])
            ends[name] = np.stack([wm.isotonic(wm.advance(f,d,context,z,a,"scalar"))
                                   for a in range(len(levels))],axis=1)
        saved.update({key+"observed_markers":observed,key+"matched_K":km,key+"measured_cut":truth_cut})
        for model in cuts:
            saved[key+"cut_"+model],saved[key+"end_"+model] = cuts[model],ends[model]
        a = np.searchsorted(levels,held.split("to")[1])
        saved["strict_edges"] = strict
        saved["strict_truth"] = pop[strict[:,1]]
        for s,e in strict:
            j = pos_te[s]
            if lib[e]!=held or clones[s]!=clones[e]:
                raise ValueError("Strict route has an unpaired clone")
            if count[j]==0:
                continue
            for model, v in ends.items():
                if ("_matched" in model or "_swap" in model) and km[j]==0:
                    continue
                cut,end = cuts[model][j],v[j,a]
                emit(rot,"cut",held,model,s,cut-truth_cut[j])
                emit(rot,"endpoint",held,model,s,end-pop[e])
                emit(rot,"change",held,model,s,(end-cut)-(pop[e]-truth_cut[j]))
        for ctx in pairs:
            pair = f[ctx+"_test"]
            left,right = ctx.split("__")
            a,b = [np.searchsorted(levels,r.split("to")[1]) for r in (left,right)]
            s,el,er = pair.T
            if not ((lib[el]==left).all() and (lib[er]==right).all() and
                    np.array_equal(clones[el],clones[s]) and np.array_equal(clones[er],clones[s])):
                raise ValueError("Branch pair is not a shared physical clone cut")
            it = np.array([pos_te[g] for g in s],dtype=int)
            true = pop[el]-pop[er]
            saved[ctx+"_test"],saved[ctx+"_truth"] = pair,true
            for model,v in ends.items():
                residual = (v[it,a]-v[it,b])-true
                valid = km[it]>0 if "_matched" in model or "_swap" in model else count[it]>0
                for j in np.flatnonzero(valid):
                    emit(rot,"branch",ctx,model,s[j],residual[j])
                for i,j in combinations(np.flatnonzero(valid),2):
                    emit(rot,"clone_by_branch",ctx,model,s[i],residual[i]-residual[j],s[j])
    folder = out/held
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f"fold_{index}.npz",**saved)


def main(args):
    sys.path.insert(0,str(args.legacy.resolve()))
    import wm_change as change
    import wm_split as wm
    if args.out.resolve() in {args.cells.resolve(),args.run.resolve(),args.distribution.resolve()}:
        raise ValueError("Choose a separate output directory")
    source = change.source(args.cells)
    args.out.mkdir(parents=True,exist_ok=True)
    parent = json.loads((args.run/"summary.json").read_text(encoding="utf8"))
    np.savez_compressed(args.out/"cell_register.npz",library=source[0],clone=source[1],gene=source[2],
                        count=source[3],ordered_cell_rows=source[4])
    losses = []
    for held in parent["held_routes"]:
        for i in range(5):
            name = Path(held)/f"fold_{i}.npz"
            with np.load(args.run/name,allow_pickle=False) as f, np.load(args.distribution/name,allow_pickle=False) as d:
                fold(f,d,held,i,source,args.out,wm,change,losses)
    cols = ["held","fold","rotation","metric","context","method","cut_i","cut_j","clone","mse"]
    frame = pd.DataFrame(losses,columns=cols)
    frame.to_csv(args.out/"unit_losses.csv",index=False)
    scores = {}
    for (metric,model), group in frame.groupby(["metric","method"]):
        physical = group.groupby(["held","context","clone","cut_i","cut_j"]).mse.mean()
        per = physical.groupby(["held","context","clone"]).mean().groupby(["context","clone"]).mean()
        scores.setdefault(metric,{})[model] = dict(clones=int(per.index.get_level_values("clone").nunique()),
            contexts=int(per.index.get_level_values("context").nunique()),
            physical_rows=len(physical),clone_rmse=float(np.sqrt(per.groupby("clone").mean().mean())),
            by_context={str(k):float(np.sqrt(v)) for k,v in per.groupby("context").mean().items()})
    report = dict(scores=scores,folds=5,held_routes=parent["held_routes"],
                  primary="Equal-clone clone_by_branch RMSE on three rotating disjoint cut aliquots; "
                          "branch and change use observed endpoints. Each method/contrast counts physical pairs once.",
                  support="A=8, AB=16 raw markers, wide=64 scoring genes on the same 2K cut cells. "
                          "All primary methods scored only if K=floor(N/3)>0; swap and matched use min(K) inputs.",
                  clock="One observed 28-day post-cut interval. Semigroup equality is algebraic. "
                        "Only two marginal axes; rates cannot identify individual cell fates.")
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("cells","run","distribution","out"):
        parser.add_argument("--"+argument,type=Path,required=True)
    parser.add_argument("--legacy",type=Path,default=Path(__file__).resolve().parent.parent/
                        "2026-12-11-independent-branch-transfer",help="Directory containing wm_change.py and wm_split.py")
    main(parser.parse_args())
