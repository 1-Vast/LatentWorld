"""Independent replay of the destructive-sampling RNA H2 experiment. Run on the data host."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROLES = ("train", "val", "test")
# Formal 2,048 ordered ENSG IDs (newline-joined, no final newline), selected in training Tabula cells.
VOCAB_SHA = "5e1fa412b3cdeeeafe5329b2a4f6990671cfd947dd80ab0d9615783aca81c89e"
CELLS_SHA = "bd47ddc9798364706f52025420a47ef2f787c563b3a6955d6ca98b51a5a86bac"
TABULA_SHA = "3eb4008e2ff2f897d67a4a51d506bcc4fd1208d7cc1c714d04f961537465db0e"


def require(check, detail):
    if not check:
        raise ValueError(detail)


def source_audit(d, cells_path):
    genes = d["feature_names"].tolist()
    require(len(genes) == len(set(genes)) == 2048, "formal RNA gene count")
    require(hashlib.sha256("\n".join(genes).encode()).hexdigest() == VOCAB_SHA, "gene order or vocabulary")
    require(str(d["observation_unit"]) == "cell" and str(d["species"]) == "human", "observation unit")
    require(str(d["expression_unit"]) == "log1p_normalized" and d["normalization_target_sum"] == 10000, "units")
    require(set(d["split"]) == set(ROLES), "temporal roles")
    require(np.all(d["event"] == 0) and not d["active"].any(), "expected natural differentiation")
    require(hashlib.sha256(cells_path.read_bytes()).hexdigest() == CELLS_SHA, "formal cell manifest hash")

    # The manifest contains one physical cell per line, even when its timepoint
    # occurs as the endpoint of one archive row and the start of another.
    registry = {}
    positions = defaultdict(set)
    origin = {}
    seen_cells = set()
    with gzip.open(cells_path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            study, culture, line = (row[x] for x in ("study", "culture", "line"))
            pop, donor, role = (row[x] for x in ("population_id", "canonical_donor", "split"))
            day, pos = int(row["day"]), int(row["position"])
            require(pop == f"{study}/{culture}/{line}/D{day}", "population source lookup")
            require(pos not in positions[pop], "duplicate position within study population")
            positions[pop].add(pos)
            cell = (study, row["cell_id"])
            require(cell not in seen_cells, "physical cell reused across samples")
            seen_cells.add(cell)
            info = (study, f"{study}/{culture}", f"HipSci:{donor}", role, 24 * day)
            require(origin.setdefault(pop, info) == info, "conflicting population metadata")
            for physical in (("donor", donor), ("culture", study, culture),
                             ("plate", study, row["library_or_plate"])):
                require(registry.setdefault(physical, role) == role, f"split overlap {physical}")

    all_pops = set()
    for side in ("source", "target"):
        for i, pop in enumerate(d[side + "_id"]):
            all_pops.add(pop)
            expected = (d["background_id"][i], d["group_id"][i], d[side + "_canonical_donor_id"][i],
                        d["split"][i], d["source_time_hours"][i] + (d["elapsed_hours"][i] if side == "target" else 0))
            require(origin[pop] == expected, "archive and physical origin disagree")
            require(set(np.flatnonzero(d[side + "_valid"][i])) == positions[pop], "archived cell positions")
    require(all_pops == set(origin), "archive population coverage")
    require(len(seen_cells) == 35602, "formal temporal cell count")
    paths = defaultdict(list)
    for i, trajectory in enumerate(d["trajectory_id"]):
        paths[trajectory].append(i)
    windows = defaultdict(list)
    for trajectory, rows in paths.items():
        rows.sort(key=lambda i: d["step_index"][i])
        require(np.array_equal(d["step_index"][rows], np.arange(len(rows))), "edge order")
        for a, b in zip(rows, rows[1:]):
            require(d["target_id"][a] == d["source_id"][b] and d["split"][a] == d["split"][b], "H2 continuity")
            windows[str(d["split"][a])].append((a, b))
    counts = {}
    for role in ROLES:
        use = d["split"] == role
        counts[role] = {"cultures": len(set(d["group_id"][use])),
                        "canonical_donors": len(set(d["source_canonical_donor_id"][use])),
                        "trajectories": len(set(d["trajectory_id"][use])), "edges": int(use.sum()),
                        "H2_windows": len(windows[role])}
    require([counts[r]["cultures"] for r in ROLES] == [17, 5, 5], "independent culture counts")
    require([counts[r]["canonical_donors"] for r in ROLES] == [86, 47, 42], "canonical donor counts")
    return windows, {"roles": counts, "ordered_ensembl_sha256": VOCAB_SHA,
                     "cell_manifest_sha256": CELLS_SHA, "unique_sampled_cells": len(seen_cells),
                     "observational_unit": "donor-line culture population at a scheduled time; independently harvested cells"}


def check_parent(parent, d, saved, device, batch):
    import torch
    from src.world.training import load_world, read

    checkpoint = read(parent, "cpu")
    require(checkpoint["stage"] == "representation", "parent stage")
    require(checkpoint["schema"]["feature_names"] == d["feature_names"].tolist(), "parent feature axis")
    sha = hashlib.sha256(parent.read_bytes()).hexdigest()
    if sha == TABULA_SHA:
        require([h["step"] for h in checkpoint["history"]] == [48, 96, 144, 192], "Tabula training trace")
        description = "pilot Tabula, 2,080 training bags, 192 optimizer steps"
    else:
        require(checkpoint.get("control") == "random initialized encoder calibrated on same training cells"
                and not checkpoint["history"], "unrecognized parent")
        description = "calibrated random-parent control"
    held = d["split"] != "train"
    parent_groups = set(checkpoint["train_groups"]) | set(checkpoint["val_groups"])
    require(not parent_groups.intersection(d["group_id"][held]), "Tabula and temporal held cultures overlap")
    parents = set(checkpoint["used_populations"])
    require(not parents.intersection(set(d["source_id"][held]) | set(d["target_id"][held])), "parent populations")
    physical = checkpoint["physical_identity_registry"]
    registered = set().union(*(set(ids) for ids in physical.values()))
    for side in ("source", "target"):
        for field in ("sample_id", "donor_id"):
            identities = {f"{study}::{identity}" for study, identity in
                          zip(d[side + "_dataset_id"][held], d[f"{side}_{field}"][held])}
            require(not registered.intersection(identities), "physical provenance overlaps static training")
        canonical = {"canonical::" + donor for donor in d[side + "_canonical_donor_id"][held]}
        require(not registered.intersection(canonical), "canonical provenance overlaps static training")
    # Independently transform the expression with the parent statistics, and call the
    # pretrained encoder directly on the source point cloud, without a target or schedule.
    world = load_world(checkpoint, device).eval()
    mean = torch.tensor(checkpoint["stats"]["mean"], device=device, dtype=torch.float32)
    std = torch.tensor(checkpoint["stats"]["std"], device=device, dtype=torch.float32)
    require(mean.numel() == std.numel() == 2048 and bool(torch.all(std > 0)), "parent scale")
    errors = {}
    with torch.no_grad():
        for side in ("source", "target"):
            # Cover every held culture, every split, both clocks and cell-bag sizes.
            picks = []
            for group in np.unique(d["group_id"]):
                rows = np.flatnonzero(d["group_id"] == group)
                picks.extend(rows[[0, len(rows)//2, -1]])
            picks = np.unique(picks)
            worst = 0.
            for idx in np.array_split(picks, max(1, (len(picks) + batch - 1) // batch)):
                rows = torch.as_tensor(d[side + "_x"][idx], device=device)
                valid = torch.as_tensor(d[side + "_valid"][idx], device=device)
                mask = torch.as_tensor(d[side + "_observed"][idx], device=device)[:, None] & valid[:, :, None]
                inputs = torch.where(mask, (rows - mean) / std, 0.)
                raw, _ = world.encoder(inputs, mask)
                z = (raw - world.latent_mean) / world.latent_std
                z = ((z * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)).cpu().numpy()
                expected = saved[side + "_z"][idx]
                np.testing.assert_allclose(z, expected, rtol=2e-5, atol=2e-5)
                worst = max(worst, float(np.abs(z - expected).max()))
            errors[side] = {"rows": int(len(picks)), "max_abs_error": worst}
    return {"sha256": sha, "training": description, "encoder_replay": errors,
            "physical_scope": "Known collection, study and recorded donor identifiers; identities across anonymous atlases are unresolved."}


def check_expression(d, saved):
    for side in ("source", "target"):
        # First average the physically sampled cells in their log1p(CP10k) space.
        for i, valid in enumerate(d[side + "_valid"]):
            measured = d[side + "_observed"][i]
            expected = d[side + "_x"][i, valid].mean(axis=0, dtype="f8")[measured]
            np.testing.assert_array_equal(measured, saved[side + "_mask"][i])
            np.testing.assert_allclose(expected, saved[side + "_rna"][i, measured], rtol=2e-6, atol=2e-6)


def check_windows(d, save, p, windows):
    first, last = p["first"], p["last"]
    found = {(int(a), int(b)) for a, b in zip(first, last)}
    require(len(found) == len(first) == sum(map(len, windows.values())), "H2 duplicates or omissions")
    require(found == {pair for pairs in windows.values() for pair in pairs}, "H2 window lineage")
    for key in ("group_id", "split", "trajectory_id", "background_id", "source_canonical_donor_id"):
        np.testing.assert_array_equal(p[key], d[key][first])
    for study in np.unique(d["background_id"]):
        tr = (d["split"] == "train") & (d["background_id"] == study)
        mask = (d["source_observed"][tr] & d["target_observed"][tr]).all(axis=0)
        n = {"Cuomo": 1649, "Jerber": 1946}[study]
        require(mask.sum() == n, "temporal training-only study panel")
        take = d["background_id"][first] == study
        np.testing.assert_allclose(p["truth"][take][:, mask], save["target_rna"][last[take]][:, mask], atol=2e-6)
        np.testing.assert_allclose(p["source"][take][:, mask], save["source_rna"][first[take]][:, mask], atol=2e-6)
    return first, last


def balance(*cols):
    # Share unit mass among siblings, then divide repeated-leaf mass among its rows.
    from collections import Counter
    leaves = list(zip(*cols))
    children = defaultdict(set)
    for leaf in leaves:
        for depth in range(len(leaf)):
            children[leaf[:depth]].add(leaf[depth])
    multiplicity = Counter(leaves)
    return np.array([1 / (multiplicity[k] * np.prod([len(children[k[:j]]) for j in range(len(k))]))
                     for k in leaves])


def linear(w, key, x):
    return (x - w[key+"_mean"]) / w[key+"_scale"] @ w[key+"_coef"] + w[key+"_bias"]


def check_fit(w, key, x, y, q, penalty):
    # Verify the unique ridge solution by its normal equations, independent of
    # whether the fit used a primal or dual numerical implementation.
    q = q / q.sum()
    mx, my = q @ x, q @ y
    sx = np.sqrt(q @ (x-mx)**2)
    sx[sx < 1e-8] = 1.
    sx *= np.sqrt(x.shape[1])
    for suffix, target in (("mean",mx),("scale",sx),("bias",my)):
        np.testing.assert_allclose(w[key+"_"+suffix],target,atol=3e-9,rtol=3e-9)
    xstd = (x - mx) / sx
    residual = xstd @ w[key+"_coef"] + my - y
    np.testing.assert_allclose(xstd.T @ (q[:,None]*residual) + penalty*w[key+"_coef"], 0., atol=3e-8)


def feature(z, time, hours, study, levels):
    return np.column_stack((z, np.log1p(time/24), np.log1p(hours/24), study[:,None] == levels[None,1:]))


def paths_audit(d, e, p, w, i, j):
    s, g, traj = (d[k] for k in ("background_id","group_id","trajectory_id"))
    t, h, tr = d["source_time_hours"], d["elapsed_hours"], d["split"] == "train"
    levels = np.unique(s[tr])
    np.testing.assert_array_equal(w["train_rows"],np.flatnonzero(tr))
    np.testing.assert_array_equal(w["study_levels"], levels)
    require(float(w["ridge"]) == .1 and float(w["physical_hours_per_unit"]) == 24., "supervised units and penalty")
    node = np.r_[d["source_id"][tr], d["target_id"][tr]]
    ns, ng, nt = np.tile(s[tr],2), np.tile(g[tr],2), np.tile(traj[tr],2)
    nz = np.vstack((e["source_z"][tr],e["target_z"][tr]))
    ny = np.vstack((e["source_rna"][tr],e["target_rna"][tr]))
    qn = balance(ns,ng,nt,node)
    center = np.average(nz, axis=0, weights=qn)
    scale = np.sqrt(np.average((nz-center)**2, axis=0, weights=qn))
    scale[scale < 1e-8] = 1.
    np.testing.assert_allclose(center,w["latent_mean"],atol=5e-10)
    np.testing.assert_allclose(scale,w["latent_scale"],atol=5e-10)
    start = (e["source_z"]-center)/scale
    after = (e["target_z"]-center)/scale
    diff = (after-start)[tr]
    q = balance(s[tr], g[tr], traj[tr]) * (h[tr]/24)**2
    v = diff / (h[tr,None]/24)
    known = lambda state, clock: feature(state,clock,h[tr],s[tr],levels)
    check_fit(w,"step",known(start[tr], t[tr]+h[tr]/2),v,q,.1)
    nodes = (0.5-np.sqrt(15)/10, 0.5, 0.5+np.sqrt(15)/10)
    quadrature = np.array([5,8,5])/18
    points = [known(start[tr]+a*diff,t[tr]+a*h[tr]) for a in nodes]
    check_fit(w,"fm",np.vstack(points),np.tile(v,(3,1)),np.concatenate([a*q for a in quadrature]),.1)

    # Isolate prediction from scoring. Only the initial observed state, frozen
    # parameters, study label, and elapsed schedule enter the two open steps.
    def advance(z, rows, kind, n):
        duration = h[rows,None]/24/n
        for k in range(n):
            clock = t[rows]+k*h[rows]/n
            def rate(current, when):
                return linear(w,kind,feature(current,when,h[rows],s[rows],levels))
            if kind == "fm":
                midpoint = z + duration * rate(z,clock)/2
            else:
                midpoint = z
            z = z + duration*rate(midpoint,clock + h[rows]/(2*n))
        return z

    donor = p["donor_window"]
    ok = donor >= 0
    tags = np.column_stack((t[i], h[i], h[j]))
    for row, k in enumerate(donor):
        eligible = ((s[i] == s[i[row]]) & (d["split"][i] == d["split"][i[row]]) &
                    (g[i] != g[i[row]]) & (tags == tags[row]).all(1))
        require((k >= 0 and eligible[k]) if eligible.any() else k == -1, "illegal cross-culture swap")
    out = {}
    for kind, n in (("step",1),("fm",4)):
        mid = advance(start[i],i,kind,n)
        np.testing.assert_allclose(mid,p[kind+"_mid_z"],atol=2e-8)
        swap = np.full_like(mid,np.nan)
        swap[ok] = start[i[ok]] + mid[donor[ok]] - start[i[donor[ok]]]
        for label, z in (("",mid),("_skip",start[i]),("_swap",swap),("_restart",start[j])):
            end = advance(z,j,kind,n)
            np.testing.assert_allclose(end,p[kind+label+"_end_z"],atol=2e-8)
            out[kind+label] = end
        out[kind+"_mid"] = mid
    for n in (2,8):
        end = advance(advance(start[i],i,"fm",n),j,"fm",n)
        np.testing.assert_allclose(end,p[f"fm_rk{n}_end_z"],atol=2e-8)
        out[f"fm_rk{n}"] = end
    for k, study in enumerate(levels):
        tag = f"s{k}"
        mask = np.flatnonzero((d["source_observed"][tr & (s==study)] & d["target_observed"][tr & (s==study)]).all(0))
        np.testing.assert_array_equal(mask,w[tag+"_axes"])
        use = ns == study
        check_fit(w,tag+"_reader",(nz[use]-center)/scale,ny[use][:,mask],balance(ng[use],nt[use],node[use]),.1)
        ids = np.flatnonzero(s[i]==study)
        for method, path in out.items():
            np.testing.assert_allclose(linear(w,tag+"_reader",path[ids]),p[method][np.ix_(ids,mask)],atol=2e-8)
        truth = e["target_rna"][j[ids]][:,mask]
        for name, raw in (("direct_rna",e["source_rna"][i[ids]][:,mask]),("direct_z",start[i[ids]])):
            verify_direct(w,tag+"_"+name,raw,truth,tags[ids],d["split"][i[ids]],g[i[ids]],traj[i[ids]],
                          p[name][np.ix_(ids,mask)],p["common"][np.ix_(ids,mask)])


def verify_direct(w, key, x, y, schedule, role, group, trajectory, pred, common):
    train, val = role=="train", role=="val"
    tags, ids = np.unique(schedule,axis=0,return_inverse=True)
    rx, ry = [], []
    for k in range(len(tags)):
        take = train & (ids==k)
        weight = balance(group[take],trajectory[take])
        rx.append(np.average(x[take],axis=0,weights=weight))
        ry.append(np.average(y[take],axis=0,weights=weight))
    rx, ry = np.array(rx), np.array(ry)
    for part, ref in (("tags",tags),("ref_x",rx),("ref_y",ry)):
        np.testing.assert_allclose(w[key+"_"+part],ref,atol=2e-8)
    np.testing.assert_allclose(common,ry[ids],atol=2e-8)
    x, y0 = x-rx[ids], y-ry[ids]
    q = balance(group[train], trajectory[train])
    check_fit(w,key,x[train],y0[train],q,float(w[key+"_penalty"]))
    np.testing.assert_allclose(linear(w,key,x)+ry[ids],pred,atol=2e-8)
    grid = np.array([.001,.01,.1,1.,10.])
    np.testing.assert_array_equal(w["direct_grid"],grid)
    features = (x-w[key+"_mean"])/w[key+"_scale"]
    a = np.sqrt(q)[:,None] * features[train]
    b = np.sqrt(q)[:,None] * (y0[train] - w[key+"_bias"])
    l,v = np.linalg.eigh(a @ a.T)
    vx, vy = (features[val] @ a.T) @ v, v.T @ b
    candidates = []
    for alpha in grid:
        guess = (vx/(l+alpha)) @ vy + w[key+"_bias"] + ry[ids[val]]
        rmse = np.sqrt(np.mean((guess-y[val])**2,axis=1))
        candidates.append(np.mean([rmse[group[val]==g].mean() for g in np.unique(group[val])]))
    np.testing.assert_allclose(candidates,w[key+"_validation_rmse"],atol=3e-8)
    require(grid[np.argmin(candidates)] == w[key+"_penalty"], "direct penalty must be selected on validation")


def metrics(d,p,summary):
    comparisons = 0
    for study, report in summary["groups"].items():
        train = (d["split"]=="train") & (d["background_id"]==study)
        mask = (d["source_observed"][train] & d["target_observed"][train]).all(0)
        require(int(mask.sum())==report["axes"], "study axis count")
        for stratum, result in report["roles"].items():
            split, subtype = stratum.split("_",1)
            use = (p["split"]==split) & (p["background_id"]==study)
            if subtype=="D1_D2_D3":
                use &= (p["start_hours"]==24) & (p["first_hours"]==24) & (p["second_hours"]==24)
            else:
                require(subtype=="all","unknown schedule")
            groups = p["group_id"][use]
            require(len(groups)==result["windows"] and set(groups)==set(result["pools"]), "reported H2 groups")
            y = p["truth"][use][:,mask]
            for name, ref in result["scores"].items():
                score = p[name][use][:,mask]
                valid = np.isfinite(score).all(1)
                if name.endswith("_swap"):
                    np.testing.assert_array_equal(valid,p["donor_window"][use]>=0)
                else:
                    require(valid.all(), "missing open-loop or control endpoint")
                require(valid.sum()==ref["scored_windows"], "score coverage")
                rmse = np.sqrt(np.mean((score[valid]-y[valid])**2,axis=1))
                pool = groups[valid]
                expected = {str(g): rmse[pool==g].mean() for g in np.unique(pool)}
                require(set(expected)==set(ref["by_pool"]), "physical pool reporting")
                for g, value in expected.items():
                    np.testing.assert_allclose(value,ref["by_pool"][g],atol=2e-10)
                np.testing.assert_allclose(np.mean(list(expected.values())),ref["mean"],atol=2e-10)
                comparisons += 1
    return comparisons


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("edges","parent","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--cells", type=Path, help="defaults to the physical-cell manifest next to --edges")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--batch",type=int,default=8)
    args=cli.parse_args()
    def load_npz(path):
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    d=load_npz(args.edges)
    e=load_npz(args.out/"edges.npz")
    p=load_npz(args.out/"predictions.npz")
    w=load_npz(args.out/"weights.npz")
    summary=json.loads((args.out/"summary.json").read_text(encoding="utf8"))
    windows, origin=source_audit(d,args.cells or args.edges.with_name("cell_manifest.tsv.gz"))
    origin["stage1a"]=check_parent(args.parent,d,e,args.device,args.batch)
    require(summary["parent_hash"]==origin["stage1a"]["sha256"], "reported parent hash")
    require(summary["archive_hash"]=="047cf2912515bc49f8e76ea194be01e33e16970ac4f50b82b4384fb231531443"
            and hashlib.sha256(args.edges.read_bytes()).hexdigest()==summary["archive_hash"], "formal source SHA256")
    check_expression(d,e)
    first,last=check_windows(d,e,p,windows)
    for field,value in (("source_id",d["source_id"][first]),("mid_id",d["source_id"][last]),
                        ("end_id",d["target_id"][last]),("start_hours",d["source_time_hours"][first]),
                        ("first_hours",d["elapsed_hours"][first]),("second_hours",d["elapsed_hours"][last])):
        np.testing.assert_array_equal(p[field],value)
    paths_audit(d,e,p,w,first,last)
    result={"verified":True,**origin,"verified_score_records":metrics(d,p,summary),
            "replayed_H2_windows":len(first),
            "open_loop": "Both transitions replayed from first RNA only, frozen weights, study, and physical schedule.",
            "restart": "Only restart uses the separately sampled observed intermediate population.",
            "selection": "Direct penalty grid independently recomputed on validation cultures.",
            "target": "RNA means on training-defined observed panels. No paired-cell or drug-action outcome."}
    (args.out/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
