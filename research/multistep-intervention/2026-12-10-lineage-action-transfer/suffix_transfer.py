"""Learn CHLA-9 reduced states on one fixed panel and test transfer to its complement."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import transfer as base


RANK = 2
METHODS = ("propagated", "instant", "rrr", "pca")


def centered_stage(x, phase, w):
    result = x.copy()
    for p in np.unique(phase):
        ix = phase == p
        result[ix] -= np.average(x[ix], axis=0, weights=w[ix])
    return result


def covariance(x, w):
    return x.T @ (w[:, None] * x)


def eig(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return values[::-1], vectors[:, ::-1]


def basis_from(spectrum, axes, reference):
    rank = int(np.sum(spectrum > max(1e-12, 1e-10 * spectrum[0])))
    used = min(rank, RANK)
    q = np.linalg.qr(axes[:, :used], mode="reduced")[0]
    if used < RANK:
        residual = np.eye(len(reference)) - q @ q.T
        _, fallback = eig(residual @ reference @ residual)
        # Retain only linearly independent columns, even if the entire data are constant.
        for v in np.column_stack((fallback, np.eye(len(reference)))).T:
            v = v - q @ (q.T @ v)
            length = np.linalg.norm(v)
            if length > 1e-8:
                q = np.column_stack((q, v / length))
            if q.shape[1] == RANK:
                break
    return q, rank


def field_affine(field, phase):
    """Row perturbations obey dz_out=dz_in@J; last row is the velocity offset."""
    coef = field["coef"] / field["scale"][:, None]
    d = coef.shape[1]
    a = coef[:d] + (phase % 2) * coef[d + 2:]
    b = base.apply(field, base.conditioned(np.zeros((1, d)), np.array([phase])))[0]
    return a, b


def affine_rk(a, b):
    """Augmented row-affine matrix for four explicit midpoint substeps."""
    g = np.zeros((len(b) + 1, len(b) + 1))
    g[:-1, :-1] = a
    g[-1, :-1] = b
    step = np.eye(len(g)) + g / 4 + g @ g / 32
    return np.linalg.matrix_power(step, 4)


def train_context(z0, z1, ph, lin, tr):
    field = base.train_field(z0, z1, ph, lin, tr)
    p, line = ph[tr], lin[tr]
    w = base.unit_weights(line)
    oof = np.empty_like(z0[tr])
    for g in np.unique(line):
        inner = tr[line != g]
        subset = line == g
        assert not np.any(lin[inner] == g)
        inner_field = base.train_field(z0, z1, ph, lin, inner)
        oof[subset] = base.propagate(z0[tr[subset]], p[subset], inner_field)
    x = centered_stage(z1[tr], p, w)
    xpred = centered_stage(oof, p, w)
    j = []
    jac_fd = []
    dim = z0.shape[1]
    for k in range(2):
        a, b = field_affine(field, k)
        j.append(affine_rk(a, b)[:-1, :-1])
        # Independent finite differences of the complete 8-dimensional integrator.
        # For this affine field, symmetric unit perturbations give exact slopes.
        phases = np.full(dim, k)
        center = w @ z0[tr]
        plus = base.propagate(center + np.eye(dim), phases, field)
        minus = base.propagate(center - np.eye(dim), phases, field)
        jac_fd.append((plus - minus) / 2)
    np.testing.assert_allclose(j, jac_fd, rtol=1e-8, atol=1e-9)
    return dict(field=field, w=w, phase=p, center=w @ ((z0[tr] + z1[tr]) / 2),
                x=x, xpred=xpred, pca_cov=covariance(x, w), oof=oof,
                jacobian=np.stack(j), jacobian_fd=np.stack(jac_fd))


def directions(ctx, ya):
    p, w = ctx["phase"], ctx["w"]
    x = ctx["x"]
    h = ya - ya.mean(axis=1, keepdims=True)
    h = centered_stage(h, p, w)
    dim = x.shape[1]
    gram, instant, explicit = [np.zeros((dim, dim)) for _ in range(3)]
    slopes = np.zeros((2, dim, ya.shape[1]))
    aa, bb = np.triu_indices(ya.shape[1], 1)
    for k in np.unique(p % 2):
        rows = p % 2 == k
        mass = w[rows].sum()
        wk = w[rows] / mass
        c = np.linalg.solve(covariance(x[rows], wk) + .1 * np.eye(dim),
                            x[rows].T @ (wk[:, None] * h[rows]))
        slopes[k] = c
        jc = ctx["jacobian"][k] @ c
        gram += mass * jc @ jc.T
        instant += mass * c @ c.T
        # Sum over all unordered pair slopes is m times the centered column Gram.
        row_grad = ctx["jacobian_fd"][k] @ (c[:, aa] - c[:, bb])
        explicit += mass * (row_grad @ row_grad.T) / ya.shape[1]
    np.testing.assert_allclose(explicit, gram, rtol=1e-8, atol=1e-10)
    xp = ctx["xpred"]
    sx = covariance(xp, w) + .1 * np.eye(dim)
    s, v = eig(sx)
    whiten = (v / np.sqrt(s)) @ v.T
    cross = xp.T @ (w[:, None] * h)
    u, singular, _ = np.linalg.svd(whiten @ cross, full_matrices=False)
    mats = {"propagated":eig(gram), "instant":eig(instant), "pca":eig(ctx["pca_cov"]),
            "rrr":(singular, whiten @ u)}
    basis, audit = {}, dict(gram=gram, gram_pairwise=explicit, instant_gram=instant,
                            a_reader_centered=slopes, rrr_metric=sx, rrr_cross=cross)
    for name, (values, axes) in mats.items():
        basis[name], effective = basis_from(values, axes, ctx["pca_cov"])
        audit[name+"_spectrum"] = values
        audit[name+"_effective_rank"] = np.array(effective)
    for name in ("instant", "rrr", "pca"):
        cos = np.linalg.svd(basis["propagated"].T @ basis[name], compute_uv=False)
        audit["angles_deg_"+name] = np.rad2deg(np.arccos(np.clip(cos, 0, 1)))
    return basis, audit


def reduce_flow(z, phases, field, center, basis):
    s = (z - center) @ basis
    def speed(value):
        lifted = center + value @ basis.T
        return base.apply(field, base.conditioned(lifted, phases)) @ basis
    for _ in range(4):
        s += speed(s + speed(s) / 8) / 4
    # Independent affine composition in the reduced coordinates for every actual stage.
    direct = np.empty_like(s)
    for phase in np.unique(phases):
        rows = phases == phase
        a, b = field_affine(field, phase)
        op = affine_rk(basis.T @ a @ basis, (center @ a + b) @ basis)
        u = (z[rows] - center) @ basis
        direct[rows] = (np.column_stack((u, np.ones(len(u)))) @ op)[:, :-1]
    np.testing.assert_allclose(s, direct, rtol=1e-8, atol=1e-9)
    return s


def save_model(out, prefix, model):
    out.update({prefix+"_"+k:v for k, v in model.items()})


def inner_pairs(tr, ph, line):
    for pair in itertools.combinations(np.unique(line[tr]), 2):
        held = np.isin(line[tr], pair)
        stage = ph[tr[held]]
        both = [p for p in np.unique(stage) if np.count_nonzero(stage == p) == 2]
        test = tr[held & np.isin(ph[tr], both)]
        if len(test):
            yield tr[~held], test


def direct_models(z0, x0, ph, line, y, tr, te):
    splits = list(inner_pairs(tr, ph, line))
    grid, out, predictions = [], {}, {}
    for name in ("rna", "latent"):
        blocks = base.direct_inputs(z0, x0, ph, name)
        for a in base.PENALTIES:
            losses = []
            for train, val in splits:
                fitted = base.direct_fit(blocks, y, line, train, a)
                e = base.direct_predict(fitted, blocks, val) - y[val]
                for p in np.unique(ph[val]):
                    i, j = np.flatnonzero(ph[val] == p)
                    loss = float(base.branch_mse(e[i] - e[j]))
                    losses.extend([(line[val[i]], p, loss), (line[val[j]], p, loss)])
            if losses:
                f = pd.DataFrame(losses, columns=["line","phase","loss"])
                score = f.groupby(["line","phase"]).loss.mean().groupby(level=0).mean().mean()
            else:
                score = np.nan
            grid.append((name, a, score))
        chosen = min((g for g in grid if g[0] == name), key=lambda g:g[2])[1] if splits else .1
        fit = base.direct_fit(blocks, y, line, tr, chosen)
        predictions["direct_"+name] = base.direct_predict(fit, blocks, te)
        save_model(out, "direct_"+name, fit)
    kind = min(grid,key=lambda g:g[2])[0] if splits else "rna"
    predictions["direct_selected"] = predictions["direct_"+kind]
    out.update(direct_inner_model=np.array([g[0] for g in grid]),
               direct_inner_grid=np.array([[g[1],g[2]] for g in grid]),
               direct_inner_n_pairs=np.array(len(splits)), direct_choice=np.array(kind))
    return predictions, out


def split_run(d, z0, z1, x0, y, tr, te, ctx, a, b):
    line, ph = d["lineage"], d["phase"]
    bases, profile = directions(ctx, y[np.ix_(tr, a)])
    # Replace the complete scoring panel and every outer test label before repeating selection.
    changed = y.copy()
    changed[:, b] = 1e3 + np.arange(len(y))[:, None] + np.arange(len(b))
    changed[te] = -1e3
    replay, replay_profile = directions(ctx, changed[np.ix_(tr, a)])
    for name in METHODS:
        np.testing.assert_array_equal(bases[name] @ bases[name].T, replay[name] @ replay[name].T)
        np.testing.assert_array_equal(profile[name+"_spectrum"], replay_profile[name+"_spectrum"])
    field, center, w = ctx["field"], ctx["center"], ctx["w"]
    phase = ph[te]
    train_y = y[np.ix_(tr, b)]
    state0, state1 = z0[te], z1[te]
    donor = np.array([np.flatnonzero((phase == p) & (line[te] != g)).item()
                      for p,g in zip(phase, line[te])])
    assert np.array_equal(np.sort(donor), np.arange(len(te)))
    assert not set(d["mid"][te]) & set(np.r_[d["start"][tr], d["mid"][tr]])
    train_full = base.propagate(z0[tr], ph[tr], field)
    train_speed = base.apply(field, base.conditioned(z0[tr], ph[tr]))
    truth = y[np.ix_(te, b)]
    predictions = {}
    out = dict(train=tr, test=te, donor_row=te[donor], panel_a=a, panel_b=b, truth=truth,
               center=center, train_weight=w, cfm_jacobian=ctx["jacobian"], train_oof_mid=ctx["oof"],
               train_pca_cov=ctx["pca_cov"], source_sample=d["start"][te], mid_sample=d["mid"][te],
               poisoned_targets_basis_equal=np.array(True), **profile)
    save_model(out, "field", field)
    for name in METHODS:
        v = bases[name]
        np.testing.assert_allclose(v.T @ v, np.eye(RANK), atol=2e-10)
        s0 = (state0-center) @ v
        mid = reduce_flow(state0, phase, field, center, v)
        true_mid = (state1-center) @ v
        actual_train = (z1[tr]-center) @ v
        reader = base.fit(base.conditioned(actual_train, ph[tr]), train_y, w, .1)
        for label, state in (("",mid), ("_swap",s0+(mid-s0)[donor]),
                             ("_skip",s0), ("_restart",true_mid)):
            predictions[name+label] = base.apply(reader, base.conditioned(state, phase))
        save_model(out, name+"_reader", reader)
        reduced = reduce_flow(z0[tr], ph[tr], field, center, v)
        closure = reduced - (train_full-center) @ v
        lost = train_speed - (train_speed @ v) @ v.T
        out.update({name+"_basis":v, name+"_source":s0, name+"_mid":mid, name+"_observed_mid":true_mid,
                    name+"_train_projection_integration_mse":w @ (closure**2).mean(axis=1),
                    name+"_train_lost_velocity_energy":w @ (lost**2).sum(axis=1),
                    name+"_train_full_velocity_energy":w @ (train_speed**2).sum(axis=1)})
    common = []
    for p in phase:
        match = ph[tr] % 2 == p % 2
        common.append(base.unit_weights(line[tr[match]]) @ train_y[match])
    predictions["zero"] = np.vstack(common)
    direct_pred, direct_info = direct_models(z0, x0, ph, line, y[:, b], tr, te)
    predictions.update(direct_pred)
    out.update(direct_info)
    out.update(predictions)
    return predictions, out


def add_scores(te, d, truth, predictions, rows, pairs):
    line, phase = d["lineage"][te], d["phase"][te]
    a,b = np.triu_indices(truth.shape[1], 1)
    for method, yp in predictions.items():
        error = yp - truth
        mse = (error**2).mean(axis=1)
        branch = base.branch_mse(error)
        explicit = error[:,a] - error[:,b]
        np.testing.assert_allclose(branch, (explicit**2).mean(axis=1), atol=1e-11)
        for g,p,m,v in zip(line,phase,mse,branch):
            rows.append((method,int(g),int(p),float(m),float(v),np.nan))
        for p in np.unique(phase):
            i,j = sorted(np.flatnonzero(phase == p), key=lambda n:line[n])
            double = float(base.branch_mse(error[i]-error[j]))
            np.testing.assert_allclose(double, np.mean((explicit[i]-explicit[j])**2), atol=1e-11)
            pairs.append((method,int(line[i]),int(line[j]),int(p),double))


def run(d, out, forward):
    mode = "past_only" if forward else "leave_lineages_and_cycle"
    folders = [out/mode/label for label in ("even_to_odd","odd_to_even")]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    z, ph, line = d["static_z"], d["phase"], d["lineage"]
    z0, z1 = z[d["start"]], z[d["mid"]]
    x0 = d["rna"][d["start"]][:,d["observed"]].astype(float)
    y = d["replicates"].mean(axis=2)
    labels = np.arange(y.shape[1])
    rows, pairs, profiles = [[],[]], [[],[]], [[],[]]
    nfold = 0
    for nfold,(tr,te) in enumerate(base.folds(d,forward), 1):
        ctx = train_context(z0,z1,ph,line,tr)
        for k,folder in enumerate(folders):
            a,b = labels[k::2], labels[1-k::2]
            pred, archive = split_run(d,z0,z1,x0,y,tr,te,ctx,a,b)
            np.savez_compressed(folder/f"fold_{nfold-1:03d}.npz", **archive)
            add_scores(te,d,archive["truth"],pred,rows[k],pairs[k])
            profile = {"fold":nfold-1, "training_lineages":int(len(np.unique(line[tr]))),
                       "training_edges":len(tr), "held_lineages":list(map(int,np.unique(line[te]))),
                       "held_cycle":int(ph[te][0]//2+1), "test_edges":len(te),
                       "inner_direct_pairs":int(archive["direct_inner_n_pairs"])}
            for name in METHODS:
                profile[name+"_effective_rank"] = int(archive[name+"_effective_rank"])
                profile[name+"_closure_rmse"] = float(np.sqrt(archive[name+"_train_projection_integration_mse"]))
                energy = float(archive[name+"_train_full_velocity_energy"])
                profile[name+"_lost_velocity_fraction"] = (float(archive[name+"_train_lost_velocity_energy"])/energy
                                                           if energy else None)
            for name in ("instant","rrr","pca"):
                profile["principal_angles_deg_"+name] = archive["angles_deg_"+name].tolist()
            profiles[k].append(profile)
    if not nfold:
        return {"folds":0}
    scores = {}
    for k,folder in enumerate(folders):
        summary = base.summarized(rows[k],pairs[k],d)
        scores[folder.name] = summary
        (folder/"fold_profiles.json").write_text(json.dumps(profiles[k],indent=2,allow_nan=False)+"\n")
        (folder/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        pd.DataFrame([r[:-1] for r in rows[k]],columns=["method","lineage","phase","menu_mse","branch_mse"]).to_csv(folder/"window_losses.csv",index=False)
        pd.DataFrame(pairs[k],columns=["method","left","right","phase","interaction_mse"]).to_csv(folder/"paired_losses.csv",index=False)
    both = {}
    for name in scores[folders[0].name]["scores"]:
        both[name] = float(np.sqrt(np.mean([s["scores"][name]["lineage_by_action_rmse"]**2 for s in scores.values()])))
    # Report transfer consistently for each suffix panel, rather than relying on pooled means.
    comparators = ("instant","rrr","pca","zero","direct_selected","propagated_swap")
    passed = all(s["scores"]["propagated"]["lineage_by_action_rmse"] < s["scores"][key]["lineage_by_action_rmse"]
                 for s in scores.values() for key in comparators)
    return {"folds":nfold,"panels":scores,"pooled_lineage_by_action_rmse":both,
            "both_panels_pass_all_predeclared_comparisons":passed}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--populations",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    with np.load(args.populations, allow_pickle=False) as src:
        d = {k:src[k] for k in ("lineage","phase","static_z","replicates","action_id",
                                 "action_concentration","start","mid","observed","rna")}
    actions = d["action_id"]
    assert d["replicates"].shape == (36,48,3) and d["static_z"].shape[1] == 8
    assert len(np.unique(d["lineage"])) == 7
    np.testing.assert_array_equal(actions,np.unique(actions))
    assert np.isfinite(d["replicates"]).all() and np.isfinite(d["action_concentration"]).all()
    args.out.mkdir(parents=True,exist_ok=True)
    result = {"population_sha256":base.sha(args.populations), "rank":RANK,
              "registered_order":actions.tolist(), "registered_doses":d["action_concentration"].tolist(),
              "population_edges":len(d["lineage"]), "physical_lineages":len(np.unique(d["lineage"])),
              "actions_per_panel":24,"unordered_contrasts_per_panel":276,
              "functional_suffix":"Normalized split-culture response; no post-suffix RNA"}
    for name,forward in (("leave_lineages_and_cycle",False),("past_only",True)):
        result[name] = run(d,args.out,forward)
        print(name,result[name]["folds"],result[name].get("pooled_lineage_by_action_rmse",{}),flush=True)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.out/"verification.json").write_text(json.dumps(dict(
        verified=True, tests=["full RK2 Jacobian symmetric differences",
            "explicit action-pair propagated Gram matrix", "orthonormal fixed two-dimensional bases",
            "B-panel and held-A replacement preserves spectra and projectors",
            "augmented affine reduced RK2 composition", "explicit pairwise and double contrasts"],
        folds={k:result[k]["folds"] for k in ("leave_lineages_and_cycle","past_only")}),indent=2)+"\n")


if __name__ == "__main__":
    main()
