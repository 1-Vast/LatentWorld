"""Independently replay the frozen RNA update and audit the unique fit on allowed labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in (f.files if keys is None else keys.split())}


def same(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-9, equal_nan=True, err_msg=label)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mass(q, ids):
    """Divide mass equally among children, then among identical leaves."""
    weight = np.zeros(len(ids))
    def split(index, level, value):
        if not level:
            weight[index] = value / len(index)
            return
        values = q[level[0]][ids[index]]
        choices = np.unique(values)
        for choice in choices:
            split(index[values == choice], level[1:], value / len(choices))
    split(np.arange(len(ids)), ("study", "group_id", "trajectory_id", "query_parent", "horizon"), 1.)
    return weight


def geometry(d, c, w, q, excluded):
    edge = {name: i for i, name in enumerate(d["source_id"])}
    require(len(edge) == len(d["split"]), "ambiguous physical origin")
    following = {i: edge[v] for i, v in enumerate(d["target_id"]) if v in edge}
    first, cut = c["first"], c["last"]
    require(len(first) == len(following) and set(zip(first, cut)) == set(following.items()), "all physical cuts")
    for i, j in following.items():
        for field in ("trajectory_id", "split", "group_id", "background_id", "source_canonical_donor_id"):
            np.testing.assert_equal(d[field][i], d[field][j])
        np.testing.assert_equal(d["source_time_hours"][i]+d["elapsed_hours"][i], d["source_time_hours"][j])
    for key in ("group_id", "source_canonical_donor_id"):
        require(all(len(set(d["split"][d[key] == name])) == 1 for name in np.unique(d[key])), key+" crosses roles")
    expect = {(p, 1, j) for p, j in enumerate(cut)}
    expect.update((p, 2, following[j]) for p, j in enumerate(cut) if j in following)
    p, k, e = (q[key] for key in ("query_parent", "horizon", "target_edge"))
    require(len(p) == len(expect) and set(zip(p, k, e)) == expect, "missing or repeated physical query")
    i, j = first[p], cut[p]
    for key, value in {"source_edge":i, "cut_edge":j, "trajectory_id":d["trajectory_id"][i],
                      "group_id":d["group_id"][i], "donor_id":d["source_canonical_donor_id"][i],
                      "split":d["split"][i], "source_id":d["source_id"][i], "cut_id":d["source_id"][j],
                      "target_id":d["target_id"][e], "source_hours":d["source_time_hours"][i],
                      "cut_hours":d["source_time_hours"][j], "target_hours":d["source_time_hours"][e]+d["elapsed_hours"][e],
                      "feature_names":d["feature_names"], "studies":w["studies"], "support":w["support"]}.items():
        np.testing.assert_array_equal(q[key], value)
    s = np.searchsorted(w["studies"], d["background_id"][i])
    np.testing.assert_array_equal(q["study"], s)
    np.testing.assert_array_equal(w["studies"][s], d["background_id"][i])
    np.testing.assert_array_equal(q["hours_after_cut"], q["target_hours"]-q["cut_hours"])
    two = k == 2
    require(two.any() and np.all((w["studies"][s[two]] == "Cuomo") & (q["source_hours"][two] == 0)
                               & (q["cut_hours"][two] == 24) & (q["target_hours"][two] == 72)), "long-horizon scope")
    genes = d["feature_names"].astype(str)
    require(len(set(genes)) == len(genes), "duplicate gene IDs")
    ix = sorted((j for j in range(len(genes)) if j not in excluded),
                key=lambda j: (hashlib.sha256(genes[j].encode()).hexdigest(), genes[j]))
    half = np.full(len(genes), -1)
    half[ix[::2]], half[ix[1::2]] = 0, 1
    np.testing.assert_array_equal(q["gene_half"], half)
    stage = w["stage_index"][len(d["split"])+e]
    offset = w["predict4_reader_bias"] + w["rna_reference"][stage]
    support = w["support"][s]
    D = w["predict4_reader_slope"]
    same(q["reader_slope"], D, "frozen reader")
    def step(z, ids, nodes):
        study = s[ids]
        unit = w["time_unit"][study]
        t, h = d["source_time_hours"][nodes]/unit, d["elapsed_hours"][nodes]/unit
        def velocity(y, now):
            logt = np.log1p(now)
            v = np.column_stack((y, logt, logt**2, study[:, None] == np.arange(1,len(w["studies"]))))
            return ((v-w["predict4_field_mean"])/w["predict4_field_scale"]) @ w["predict4_field_coef"] + w["predict4_field_bias"]
        for phase in range(4):
            now = t+phase*h/4
            z = z + h[:,None]/4 * velocity(z+h[:,None]/8*velocity(z,now), now+h/8)
        return z
    ids = np.arange(len(s))
    def roll(mid):
        z = step(mid, ids, j)
        z[two] = step(z[two], ids[two], e[two])
        return z
    def decode(z):
        return np.where(support, z@D+offset, np.nan)
    mid = step(c["predict4_source_z"][p], ids, i)
    same(c["predict4_mid_z"][p], mid, "prior reconstructed from origin")
    same(q["mid_z"], mid, "archived cut")
    same(q["true_mid_z"], c["predict4_true_mid_z"][p], "full information reference")
    z = roll(mid)
    same(q["open_z"], z, "open latent")
    open_y = decode(z)
    same(q["open_rna"], open_y, "open RNA")
    # The symmetric perturbations use the complete affine rollout, including all substeps.
    J = np.stack([(roll(mid+v)-roll(mid-v))/2 for v in np.eye(8)], axis=1)
    same(q["transition"], J, "finite-difference propagation")
    truth = np.where(support, d["target_rna"][e], np.nan)
    same(q["truth"], truth, "raw terminal population RNA")
    return mid, open_y, J, truth, roll, decode


def stationary(K, saved_penalty, blocks):
    """Trace and derivative of the loss, without constructing the production normal matrix."""
    gradient = np.zeros_like(K)
    trace = 0.
    magnitude = 0.
    for X, Y, b, wt in blocks:
        err = X@K@b-Y
        n = b.shape[1]
        gradient += (X.T@(wt[:,None]*err)@b.T)/n
        magnitude += np.linalg.norm(X.T@(wt[:,None]*Y)@b.T)/n
        trace += (wt@np.sum(X**2,axis=1))*np.sum(b*b)/n
    penalty = .1*trace/K.size
    require(penalty > 0, "gain uniqueness requires positive ridge")
    same(saved_penalty, penalty, "trace-scaled ridge")
    norm = np.linalg.norm(gradient+penalty*K)
    require(norm < 2e-8*max(magnitude, 1e-8)+1e-12, "gain fails independent stationary equation")
    return float(norm)


def audit_gain(q, rows, weights, x, z, J, D, open_y, truth, half, d, cw):
    wt = mass(q, rows)
    np.testing.assert_array_equal(weights["train_rows"], rows)
    same(weights["train_weight"], wt, "biological hierarchy")
    same(weights["alpha_ratio"], .1, "frozen ridge ratio")
    ref = np.average(J[rows], weights=wt, axis=0)
    same(weights["reference_transition"], ref, "fixed transport control")
    ix = q["source_edge"]
    ax = np.flatnonzero(cw["support"].any(0))
    np.testing.assert_array_equal(weights["native_axes"], ax)
    raw = d["source_rna"][np.ix_(ix,ax)]-cw["rna_reference"][np.ix_(cw["stage_index"][ix],ax)]
    raw = np.where(cw["support"][np.ix_(q["study"],ax)],raw,0.)
    clock = np.column_stack((q["study"],q["source_hours"]/24,q["cut_hours"]/24,q["hours_after_cut"]/24,q["horizon"]))
    span = (q["target_hours"]-q["cut_hours"])/cw["time_unit"][q["study"]]-1.
    interaction = x*span[:,None]
    time_x = np.column_stack((x,interaction))
    native_blocks = (raw, d["source_z"][ix], x, clock, interaction)
    parts = []
    for n, b in enumerate(native_blocks):
        mu = wt@b[rows]
        sd = np.sqrt(wt@((b[rows]-mu)**2))
        sd[sd<1e-8] = 1.
        scale = np.sqrt(len(native_blocks)*b.shape[1])*sd
        same(weights[f"native_mean{n}"], mu, "native mean")
        same(weights[f"native_scale{n}"], scale, "native scale")
        parts.append((b-mu)/scale)
    f = np.column_stack(parts)
    basis = weights["native_feature_basis"]
    same(basis.T@basis,np.eye(basis.shape[1]),"native orthonormal basis")
    singular = np.linalg.svd(np.sqrt(wt)[:,None]*f[rows],compute_uv=False)
    same(weights["native_singular"],singular,"train-only native singular values")
    require(basis.shape[1] == sum(singular > singular[0]*1e-9), "native training rank")
    tail = np.linalg.norm(singular[basis.shape[1]:])
    actual_tail = np.linalg.norm(np.sqrt(wt)[:,None]*(f[rows]-(f[rows]@basis)@basis.T))
    require(abs(actual_tail-tail) < 1e-9*max(1.,singular[0]), "training feature subspace")
    wide = f@basis
    # Construct a physically blinded target array: no held-split, opposite-half, or
    # disallowed D3 value can enter the stationarity check, even through a mean.
    residual = np.full(truth.shape,np.nan,dtype=np.float64)
    for study in np.unique(q["study"][rows]):
        r = rows[q["study"][rows]==study]
        a = np.flatnonzero(q["support"][study] & (q["gene_half"]==half))
        sel = np.ix_(r,a)
        residual[sel] = truth[sel]-open_y[sel]
    groups = np.column_stack((q["study"][rows],q["cut_hours"][rows],q["target_hours"][rows],q["horizon"][rows]))
    _, codes = np.unique(groups,axis=0,return_inverse=True)
    maxima = {}
    for name, design in (("future",x),("end",x),("fixed",x),("native",wide),("time_direct",time_x)):
        blocks = []
        for group in np.unique(codes):
            mask = codes == group
            r = rows[mask]
            a = np.flatnonzero(q["support"][q["study"][r[0]]] & (q["gene_half"]==half))
            B = D[:,a]
            if name=="future":
                B = J[r[0]]@B
            if name=="fixed":
                B = ref@B
            blocks.append((design[r],residual[np.ix_(r,a)],B,wt[mask]))
        maxima[name] = stationary(weights[name+"_K"], weights[name+"_penalty"], blocks)
    maxima["state"] = stationary(weights["state_K"],weights["state_penalty"],
                                 [(x[rows],q["true_mid_z"][rows]-z[rows],np.eye(8),wt)])
    return maxima, wide, time_x


def metrics(q, values, truth, half, report):
    count = 0
    expected_keys = set()
    long_parents = set(q["query_parent"][q["horizon"]==2])
    matched = np.array([p in long_parents and h==1 for p,h in zip(q["query_parent"],q["horizon"])])
    require(set(q["query_parent"][matched])==long_parents and matched.sum()==len(long_parents), "one short endpoint per long parent")
    for study, name in enumerate(q["studies"]):
        axes = np.flatnonzero(q["support"][study] & (q["gene_half"]==half))
        for role in ("val","test"):
            for label,eligible in (("h1",q["horizon"]==1),("h2",q["horizon"]==2),("h1_same_as_h2",matched)):
                r = np.flatnonzero((q["study"]==study)&(q["split"]==role)&eligible)
                if not len(r):
                    continue
                key = f"{name}/{role}/{label}"
                expected_keys.add(key)
                scored = set()
                for method, pred in values.items():
                    ids = r[np.isfinite(pred[np.ix_(r,axes)]).all(1)]
                    if not len(ids):
                        continue
                    record = report[key][method]
                    scored.add(method)
                    weight = mass(q,ids)
                    y = truth[np.ix_(ids,axes)]
                    err = pred[np.ix_(ids,axes)]-y
                    rm = np.sqrt(np.mean(err**2,axis=1))
                    same([record["rows"],record["rmse"],record["mse"]],[len(ids),weight@rm,weight@(rm**2)],key+"/"+method)
                    pools = q["group_id"][ids]
                    require(set(record["by_pool"])==set(pools),"pool support")
                    for g in np.unique(pools):
                        mask = pools==g
                        same(record["by_pool"][str(g)],np.average(rm[mask],weights=weight[mask]),"pool RMSE")
                    _, tags = np.unique(np.column_stack((q["cut_hours"][ids],q["target_hours"][ids])),axis=0,return_inverse=True)
                    def within(arr):
                        total = 0.
                        for tag in np.unique(tags):
                            take = tags==tag
                            centered = arr[take].copy()
                            centered -= np.average(arr[take],weights=weight[take],axis=0)
                            total += weight[take]@np.mean(centered**2,axis=1)
                        return total
                    null = within(y)
                    if null > 0:
                        same(record["within_r2"],1-within(err)/null,"within-stage R2")
                    else:
                        require(record["within_r2"] is None,"undefined within-stage R2")
                    count += 1
                require(scored==set(report[key]), "summary method support")
    require(expected_keys==set(report), "summary study/role/horizon support")
    return count


def main(args):
    summary = json.loads((args.out/"summary.json").read_text())
    registry = json.loads((args.panel_control/"summary.json").read_text())
    paths = {"edges":args.edges, "capacity_weights":args.capacity/"weights.npz",
             "capacity_predictions":args.capacity/"predictions.npz", "panel_summary":args.panel_control/"summary.json"}
    hashes = {k:digest(v) for k,v in paths.items()}
    expected = (
        ("69faa4cca8cd4f9409ebe1462669e4124fccc9e818fa023069069f98523dedc4",
         "ff830e385c02f875d40fed1176d43988e05d98df0db3cfa756fdbd65a3c6ae4e",
         "5a984c7287e6fe0c8372fc98b750d6b10b73a140e159473008bfe85ac4365ee1") if args.rebuilt_profile else
        ("ec7623bcddbf76d64dbb66ae2b7bd142fc62f4f192188b72c68ba5f611cb9345",
         "0227548873fda936756e8d501b182d45c8125b6e63c53f3eab08c9df8b4d5b87",
         "b3650b8ac17b827d687a5fe4e943c329aad0988d222b17dbd0dbaf8173568b2b"))
    require(hashes["edges"] == registry["edge_sha256"] == summary["edge_hash"]
            == expected[0], "frozen edge archive")
    require(hashes["capacity_weights"] == summary["capacity_weights_sha"]
            == expected[1], "frozen flow and reader")
    require(hashes["capacity_predictions"] == expected[2], "frozen prior archive")
    require(hashes["panel_summary"] == summary["panels_summary_sha"], "panel registry")
    d = read(args.edges,"source_id target_id group_id trajectory_id background_id split source_canonical_donor_id "
                        "feature_names source_time_hours elapsed_hours source_z source_rna target_rna source_mask target_mask")
    cw = read(paths["capacity_weights"],"studies time_unit stage_index support predict4_reader_slope predict4_reader_bias "
              "rna_reference predict4_field_coef predict4_field_bias predict4_field_mean predict4_field_scale")
    c = read(paths["capacity_predictions"],"first last predict4_mid_z predict4_true_mid_z predict4_source_z donor_window")
    q = read(args.out/"queries.npz")
    panels = {name:read(args.panel_control/name/"predictions.npz",
                        "panel_indices donor_window first last measured_panel forecast_panel direct8_rna") for name in ("original","nonmt")}
    excluded = set()
    for name, panel in panels.items():
        ax = panel["panel_indices"]
        np.testing.assert_array_equal(ax,[r["index"] for r in registry["panels"][name]])
        np.testing.assert_array_equal(d["feature_names"][ax],[r["gene_id"] for r in registry["panels"][name]])
        for key in ("first","last","donor_window"):
            np.testing.assert_array_equal(panel[key], c[key])
        require(len(set(ax))==8 and not excluded.intersection(ax), "panels must be disjoint")
        excluded.update(ax)
    for a,name in enumerate(cw["studies"]):
        tr = (d["split"]=="train") & (d["background_id"]==name)
        np.testing.assert_array_equal(cw["support"][a],(d["source_mask"][tr]&d["target_mask"][tr]).all(axis=0))
    mid, open_y, J, truth, roll, decode = geometry(d,c,cw,q,excluded)
    D = cw["predict4_reader_slope"]
    parent = q["query_parent"]
    receipt = {}
    expected_coverage = {}
    for a,name in enumerate(cw["studies"]):
        for role in ("train","val","test"):
            for h in (1,2):
                ix = (q["study"]==a)&(q["split"]==role)&(q["horizon"]==h)
                expected_coverage[f"{name}/{role}/h{h}"] = {"rows":int(sum(ix)),
                       "pools":np.unique(q["group_id"][ix]).tolist(),"physical_hours":np.unique(q["hours_after_cut"][ix]).tolist()}
    require(summary["coverage"]==expected_coverage,"counts, independent cultures, and physical spans")
    for name, panel in panels.items():
        a = panel["panel_indices"]
        actual = d["source_rna"][np.ix_(c["last"],a)]
        forecast = (c["predict4_mid_z"]@D[:,a] + cw["predict4_reader_bias"][a]
                    + cw["rna_reference"][np.ix_(cw["stage_index"][c["last"]],a)])
        same(panel["measured_panel"],actual,"eight physical cut measurements")
        same(panel["forecast_panel"],forecast,"eight model priors")
        same(q[name+"_measured"],actual[parent],"query cut measurements")
        same(q[name+"_forecast"],forecast[parent],"query cut prior")
        np.testing.assert_array_equal(q[name+"_panel_indices"],a)
        donor = c["donor_window"]
        np.testing.assert_array_equal(q["donor_parent"],donor[parent])
        valid = donor>=0
        for k in ("split","background_id","source_time_hours"):
            np.testing.assert_array_equal(d[k][c["last"]][donor[valid]],d[k][c["last"]][valid])
        require(np.all(d["group_id"][c["last"]][donor[valid]]!=d["group_id"][c["last"]][valid]),"wrong-panel control needs another culture")
        for mode in ("joint","short_only"):
            legal = q["split"]=="train"
            if mode=="short_only":
                legal &= (q["horizon"]==1) & ~((q["studies"][q["study"]]=="Cuomo")&(q["target_hours"]>=72.))
            rows = np.flatnonzero(legal)
            wt = mass(q,rows)
            scale = np.sqrt(np.average((actual-forecast)[parent[rows]]**2,weights=wt,axis=0))
            scale[scale<1e-8] = 1.
            x = ((actual-forecast)/scale)[parent]
            wrong = ((actual[donor]-forecast)/scale)[parent]
            wrong[~valid[parent]] = np.nan
            common = np.empty_like(x)
            for study in np.unique(q["study"]):
                in_study = q["study"]==study
                for cut_hour in np.unique(q["cut_hours"][in_study]):
                    cut = in_study & (q["cut_hours"]==cut_hour)
                    used = cut[rows] if cut[rows].any() else in_study[rows]
                    common[cut] = np.average(x[rows[used]],weights=wt[used],axis=0)
            for half,label in enumerate(("A_to_B","B_to_A")):
                key = "/".join((name,mode,label))
                folder = args.out/name/mode/label
                w = read(folder/"weights.npz")
                p = read(folder/"predictions.npz")
                same(w["x_scale"],scale,"training innovation scale")
                np.testing.assert_array_equal(w["panel_indices"],a)
                grad, wide, time_x = audit_gain(q,rows,w,x,mid,J,D,open_y,truth,half,d,cw)
                # Compute priors and deployable corrections from known history and the
                # eight allowed measurements. No full cut state or endpoint truth is used.
                values = {"open":open_y}
                for method,dx in (("future",x@w["future_K"]),("state",x@w["state_K"]),("swap",wrong@w["future_K"]),
                                  ("stage",common@w["future_K"])):
                    same(p[method+"_delta_mid"], dx, method+" cut increment")
                    updated = mid+dx
                    end = roll(updated)
                    values[method] = decode(end)
                    if method=="future":
                        same(p["future_updated_mid_z"], updated, "one corrected cut per physical window")
                        same(p["future_rollout_end_z"],end,"full state propagated from the corrected cut")
                        for parent_id in np.unique(parent[q["horizon"]==2]):
                            ix = np.flatnonzero(parent==parent_id)
                            np.testing.assert_array_equal(p["future_updated_mid_z"][ix[0]],p["future_updated_mid_z"][ix[1]])
                for method,delta in (("end",x@w["end_K"]),("fixed",x@w["fixed_K"]@w["reference_transition"]),
                                     ("native",wide@w["native_K"]),("time_direct",time_x@w["time_direct_K"])):
                    same(p[method+"_delta_end"],delta,method+" terminal correction")
                    values[method] = open_y+delta@D
                # Full-information reference and privileged direct methods are audited separately.
                values["restart"] = decode(roll(c["predict4_true_mid_z"][parent]))
                same(p["restart_delta_mid"],c["predict4_true_mid_z"][parent]-mid,"full cut reference")
                direct = np.full_like(open_y,np.nan)
                for s in range(len(cw["studies"])):
                    train = rows[q["study"][rows]==s]
                    ids = np.flatnonzero(q["study"]==s)
                    ax = np.flatnonzero(cw["support"][s])
                    ww = mass(q,train)
                    target = truth[np.ix_(train,ax)]-open_y[np.ix_(train,ax)]
                    coef = w[f"residual_all_s{s}"]
                    xx = x[train]
                    lam = .1*np.average(np.sum(xx**2,axis=1),weights=ww)/xx.shape[1]
                    same(xx.T@(ww[:,None]*(xx@coef-target))+lam*coef,0,"all-label direct stationarity")
                    direct[np.ix_(ids,ax)] = open_y[np.ix_(ids,ax)]+x[ids]@coef
                values["residual_all"] = direct
                archived = np.full_like(open_y,np.nan)
                one = q["horizon"]==1
                archived[one] = panel["direct8_rna"][parent[one]]
                values["archived_native_all"] = archived
                for method, value in values.items():
                    same(p[method+"_rna"],value,method+" full RNA replay")
                count = metrics(q,values,truth,1-half,summary["scores"][key])
                receipt[key] = {"unique_gain_stationarity_norm":grad,"score_records":count,"training_queries":len(rows),
                                "fit_genes_global":int(sum(q["gene_half"]==half)),
                                "scored_genes_global":int(sum(q["gene_half"]==1-half))}
    require(set(receipt)==set(summary["scores"]),"all eight configurations")
    report = {"verified":True,"sha256":hashes,"queries":len(parent),"physical_cuts_reused_for_two_horizons":
              len(np.unique(parent[q["horizon"]==2])),"coverage":expected_coverage,"checks":receipt,
              "scope":"Gain stationarity uses only allowed training labels. Independent deployment replay uses the origin, "
                      "frozen model, physical times, and the eight cut measurements. Upstream parameters used training stages and genes."}
    if args.rebuilt_profile:
        report["input_profile"] = "Pre-registered GPU rebuild: reconstructed edges, capacity weights, and prior predictions."
    out = args.out/"update_verification.json"
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"verified":True,"configurations":len(receipt),"queries":len(parent),"receipt":str(out)}),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuilt-profile",action="store_true",help="Use the pinned GPU-reconstructed archive fingerprints.")
    for key in ("edges","capacity","panel-control","out"):
        cli.add_argument("--"+key,required=True,type=Path)
    main(cli.parse_args())

