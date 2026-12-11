"""Frozen latent states and independent Hallmark endpoints, at the second recorded interval."""
from pathlib import Path
import csv
import json
import numpy as np


ROOT = Path("/root/autodl-tmp")
HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "query/out"
FORMAL = ROOT / "lcw_stage1b_routes_20261210/large/temporal/edges.npz"
EXTERNAL = ROOT / "lcw_stage1b_twenty_20261210/external/hues8_edges.npz"
GMT = ROOT / "lcw_temporal_lineage.TiIUlxdk/operators/hallmark.gmt"
CATALOG = ROOT / "lcw_corpora_20261204/catalog/genes.tsv"
NAMES = ("HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT")
ALPHAS = (.001, .01, .1, 1.)


def extract(archive, study, panel):
    masks = archive["background_id"] == study
    stage, tags = archive["step_index"], archive["trajectory_id"]
    sx, sy = archive["source_x"], archive["target_x"]
    vx, vy = archive["source_valid"], archive["target_valid"]
    def encode(b):
        return np.quantile(b[:, panel], [.1, .3, .5, .7, .9], axis=0).T.ravel()
    records = []
    for index, name in enumerate(sorted(set(tags[masks]))):
        rows = np.flatnonzero(masks & (tags == name))
        rows = rows[np.argsort(stage[rows])]
        if len(rows) < 2:
            continue
        a, b = rows[:2]
        assert archive["target_id"][a] == archive["source_id"][b]
        end = sy[b, vy[b]]
        z2 = sx[rows[2], vx[rows[2]]] if len(rows) > 2 else end
        records.append((index, name, archive["split"][a], archive["group_id"][a],
                        np.stack([encode(sx[a, vx[a]]), encode(sx[b, vx[b]]), encode(z2)]),
                        end.mean(0), archive["elapsed_hours"][rows[:2]]))
    return {k: np.stack(v) for k, v in zip(
        ["index", "trajectory", "split", "group", "x", "end", "hours"], zip(*records))}


def coverage(f, e, weights):
    ids = f["feature_names"].tolist()
    assert ids == e["feature_names"].tolist()
    with CATALOG.open() as stream:
        symbols = {v["gene_id"]: v["gene_symbol"] for v in csv.DictReader(stream, delimiter="\t")}
    sym = np.array([symbols[g] for g in ids])
    annotations = {fields[0]: set(fields[2:]) for fields in
                   (line.rstrip().split("\t") for line in GMT.open()) if fields[0] in NAMES}
    source_masks = {}
    for df in [f, e]:
        obs = df["source_observed"] & df["target_observed"]
        for name in np.unique(df["background_id"]):
            source_masks[str(name)] = obs[df["background_id"] == name].all(0)
    shared = np.stack(list(source_masks.values())).all(0)
    excluded = np.r_[weights["genes"], weights["query"]]
    eligible = shared.copy()
    eligible[excluded] = False
    masks, logs = [], {}
    for name in NAMES:
        present = np.isin(sym, list(annotations[name]))
        keep = present & eligible
        assert len(np.unique(sym[keep])) == keep.sum()
        masks.append(np.flatnonzero(keep))
        logs[name] = dict(official=len(annotations[name]), axis=int(present.sum()),
                          by_source={s: int((v & present).sum()) for s, v in source_masks.items()},
                          shared=int((shared & present).sum()), held=int(keep.sum()), genes=sym[keep].tolist())
    logs["union_overlap"] = int(np.intersect1d(*masks).size)
    logs["input_observed_external"] = bool(source_masks["HUES8_S5"][weights["genes"]].all())
    return masks, np.flatnonzero(eligible & ~np.isin(sym, list(set.union(*annotations.values())))), logs


def random_sets(programs, bg, train_end):
    # Use only training endpoint expression to match raw mean expression (same size, no duplication).
    rng = np.random.default_rng(19101)
    mu = train_end.mean(0)
    sets = []
    for prog in programs:
        for _ in range(100):
            leftover = bg.copy()
            selected = []
            for gene in rng.permutation(prog):
                near = np.argsort(np.abs(mu[gene] - mu[leftover]), kind="stable")[:15]
                idx = rng.choice(near)
                selected.append(leftover[idx])
                leftover = np.delete(leftover, idx)
            sets.append(np.array(selected))
    return programs + sets


def group_weights(g):
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    w = 1. / counts[inv]
    return w / w.sum()


def rmse(pred, y, groups):
    return np.sqrt(group_weights(groups) @ ((pred-y)**2))


def ridge(x, y, w, lam):
    mx, my = w@x, w@y
    a, b = x-mx, y-my
    coef = np.linalg.solve((a.T*w) @ a + lam*np.eye(a.shape[1]), (a.T*w) @ b)
    return coef, my-mx@coef


def readout(x, y, group, split, route, valid_key, slots):
    tr, va = split == "train", split == "val"
    w = group_weights(group[tr])
    grid = [ridge(x[tr], y[tr], w, a) for a in ALPHAS]
    errors = np.stack([rmse(route[valid_key][:len(va)][va]@b+c, y[va], group[va]) for b,c in grid])
    best = errors.argmin(0)
    B = np.stack([fit[0] for fit in grid])[best, :, np.arange(y.shape[1])].T
    intercept = np.array([grid[i][1][j] for j,i in enumerate(best)])
    return {name: route[name]@B+intercept for name in slots}, B, intercept, best


def study(name, dat, ext, masks, background):
    weights = np.load(WEIGHTS/(name+"_weights.npz"))
    tr = dat["split"] == "train"
    sets = random_sets(masks, background, dat["end"][tr])
    def get_y(t): return np.stack([t["end"][:,s].mean(-1) for s in sets], -1)
    y = get_y(dat)
    x, group, split = dat["x"], dat["group"], dat["split"]
    n = len(x)
    if ext is not None:
        same_clock = set(map(tuple, dat["hours"])) == set(map(tuple, ext["hours"]))
        assert same_clock
        x = np.concatenate([x, ext["x"]])
    model_outputs, learned, data_record = {}, {}, {}
    def add(name, train_x, routes, valid, slots):
        p,b,c,alpha = readout(train_x[:n],y,group,split,routes,valid,slots)
        model_outputs.update({name+"_"+k:v for k,v in p.items()})
        learned.update({name+"_coef":b, name+"_intercept":c, name+"_lambda":np.array(ALPHAS)[alpha]})
    for tag in ("open","matched_pca","direct"):
        def w(k): return weights[tag+"_"+k]
        z = ((x[:,:,w("sel")]-w("xm")[None,:3,:])/w("std"))@w("U")/w("sd")
        g = w("G"); z0, z1, z2 = z.transpose(1,0,2)
        if tag == "direct":
            add(tag,z0,{"own":z0},"own",["own"])
            continue
        mid = z0@g
        routes = {"own":mid@g, "skip":z0@g, "restart":z1@g, "observed":z2}
        add(tag,z2,routes,"own",list(routes))
        # A second readout trained directly on rolled training states exposes any readout-domain shift.
        add(tag+"_rolledfit",routes["own"],routes,"own",["own"])
        if tag == "open":
            fitted = np.load(WEIGHTS/(name+"_predictions.npz"))
            test = split == "test"
            original = {int(v):i for i,v in enumerate(fitted["test_rows"])}
            lookup = [original[v] for v in dat["index"][test]]
            assert np.allclose(mid[:n][test],fitted["open_state_open0"][lookup])
            data_record["max_native_mid_diff"]=float(np.max(np.abs(mid[:n][test]-fitted["open_state_open0"][lookup])))
            data_record["max_native_endpoint_diff"]=float(np.max(np.abs(routes["own"][:n][test]-fitted["open_state_open1"][lookup])))
            for part, inds, groups, times in [
                ("test",np.flatnonzero(test),group[test],dat["hours"][test]),
                *(([("external",np.arange(n,len(x)),ext["group"],ext["hours"])]) if ext is not None else [])
            ]:
                rows, donors, pred, ws = [], [], [], []
                for i, (r, gr, tm) in enumerate(zip(inds,groups,times)):
                    others=np.flatnonzero((groups!=gr)&(times==tm).all(1))
                    if not len(others):
                        continue
                    d=inds[others]
                    h=(z0[r]+mid[d]-z0[d])@g
                    pred.extend(h@learned["open_coef"]+learned["open_intercept"])
                    rows.extend([i]*len(others)); donors.extend(others.tolist())
                    ws.extend(group_weights(groups[others]))
                learned[part+"_swap_row"]=np.asarray(rows,dtype=int)
                learned[part+"_swap_donor"]=np.asarray(donors,dtype=int)
                learned[part+"_swap_weight"]=np.array(ws)
                learned[part+"_swap_prediction"]=np.array(pred)
    raw0=x[:,0]/weights["open_std"]
    add("raw_direct",raw0,{"own":raw0},"own",["own"])
    base=group_weights(group[tr])@y[tr]
    model_outputs["common"]=np.broadcast_to(base,(len(x),len(base)))
    report={}
    for part, sel, truth, group_ids, hours in [
        ("test",np.flatnonzero(split=="test"),y[split=="test"],group[split=="test"],dat["hours"][split=="test"]),
        *(([("external",np.arange(n,len(x)),get_y(ext),ext["group"],ext["hours"])]) if ext is not None else [])
    ]:
        scores={k:rmse(v[sel],truth,group_ids) for k,v in model_outputs.items()}
        rows=learned[part+"_swap_row"]
        if len(rows):
            assert len(np.unique(rows))==len(group_ids)
            loss=(learned[part+"_swap_prediction"]-truth[rows])**2
            scores["swapped_midpoint"]=np.sqrt((group_weights(group_ids)[rows]*learned[part+"_swap_weight"])@loss)
        per_group={str(g): {k:np.sqrt(np.mean((v[sel][group_ids==g,:2]-truth[group_ids==g,:2])**2,axis=0)).tolist() for k,v in model_outputs.items()} for g in np.unique(group_ids)}
        report[part]=dict(groups=len(np.unique(group_ids)),trajectories=len(group_ids),hours=np.unique(hours,axis=0).tolist(),
            rmse={k:v[:2].tolist() for k,v in scores.items()},per_group=per_group)
        f=1-scores["open_own"]/scores["raw_direct_own"]
        report[part]["skill_vs_direct_random"]=[dict(own=float(f[j]),random_median=float(np.median(f[2+100*j:102+100*j])),
                 random_le_own=int((f[2+100*j:102+100*j]<=f[j]).sum())) for j in range(2)]
        learned[part+"_truth"]=truth;learned[part+"_groups"]=group_ids
    learned["row_id"] = dat["trajectory"] if ext is None else np.r_[dat["trajectory"],ext["trajectory"]]
    learned["row_split"] = split if ext is None else np.r_[split,np.repeat("external",len(ext["x"]))]
    for i,s in enumerate(sets): learned["set_"+str(i)]=s
    np.savez_compressed(HERE/(name+"_predictions_and_readouts.npz"),**model_outputs,**learned)
    return dict(report=report,verification=data_record,train_groups=len(set(group[tr])),validation_groups=len(set(group[split=="val"])))


if __name__ == "__main__":
    f,e=np.load(FORMAL),np.load(EXTERNAL)
    weights=np.load(WEIGHTS/"Cuomo_weights.npz")
    masks,bg,notes=coverage(f,e,weights)
    print("Program coverage",json.dumps(notes),flush=True)
    report={"coverage":notes}
    ext=extract(e,"HUES8_S5",weights["genes"])
    for name in ["Cuomo","Jerber"]:
        dat=extract(f,name,weights["genes"])
        report[name]=study(name,dat,ext if name=="Cuomo" else None,masks,bg)
    (HERE/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
