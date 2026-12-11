"""Stage 1A latent population means and two measured natural transitions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.world.data import Archive, GeneStats, observed_rows
from src.world.training import audit_parent, file_hash, load_world, read
from src.world.trajectory import paths


PENALTY = 0.1
DIRECT_GRID = (0.001, 0.01, 0.1, 1., 10.)
U, QUAD = np.polynomial.legendre.leggauss(3)
U, QUAD = (U+1)/2, QUAD/2


def balance(*levels):
    """Each available child within its parent receives equal total weight."""
    rows = np.column_stack(levels).astype(str)
    weights = np.ones(len(rows))
    parent = np.zeros(len(rows), dtype=int)
    for k in range(rows.shape[1]):
        _, first, child = np.unique(rows[:, :k+1], axis=0, return_index=True, return_inverse=True)
        weights /= np.bincount(parent[first])[parent]
        parent = child
    return weights / np.bincount(parent)[parent]


def ridge(x, y, w, alpha):
    w = w / w.sum()
    xm, ym = w @ x, w @ y
    scale = np.sqrt(w @ ((x-xm)**2))
    scale[scale < 1e-8] = 1.
    # Normalize aggregate feature energy so penalties remain meaningful for
    # 24 native coordinates and thousands of measured RNA features.
    scale *= np.sqrt(x.shape[1])
    z = np.sqrt(w)[:, None] * ((x-xm)/scale)
    v = np.sqrt(w)[:, None] * (y-ym)
    if len(z) < z.shape[1]:
        coef = z.T @ np.linalg.solve(z @ z.T + alpha*np.eye(len(z)), v)
    else:
        coef = np.linalg.solve(z.T @ z + alpha*np.eye(z.shape[1]), z.T @ v)
    return dict(mean=xm, scale=scale, bias=ym, coef=coef)


def apply(model, x):
    return (x-model["mean"])/model["scale"] @ model["coef"] + model["bias"]


def store(weights, name, model):
    weights.update({name+"_"+k: v for k, v in model.items()})


@torch.inference_mode()
def extract(archive, parent, device, batch_size):
    payload = read(parent, "cpu")
    if payload["stage"] != "representation" or archive.genes != 2048:
        raise ValueError("Expected a Stage 1A representation and a 2048-gene archive")
    audit_parent(payload, archive)
    model = load_world(payload, device).eval().requires_grad_(False)
    stats = GeneStats(**payload["stats"])
    collected = {s+"_"+k: [] for s in ("source","target") for k in ("z","rna","mask")}
    for start in range(0, archive.n, batch_size):
        ids = np.arange(start, min(archive.n,start+batch_size))
        batch = archive.batch(ids, stats, device, cap=None)
        for side in ("source", "target"):
            bag = batch[side]
            z = model.state_mean(model.initial_state(bag)).detach().cpu().numpy().astype(float)
            m = observed_rows(archive.data, side, ids)
            raw = archive.data[side+"_x"][ids]
            count = m.sum(axis=1)
            rna = np.where(m, raw, 0.).sum(axis=1, dtype=float) / np.maximum(count, 1)
            rna[count == 0] = np.nan
            for k, v in (("z",z),("rna",rna),("mask", count>0)):
                collected[side+"_"+k].append(v)
    return model, stats, {k: np.concatenate(v) for k,v in collected.items()}


def field_x(z, start_hour, edge_h, study, known):
    return np.column_stack((z, np.log1p(start_hour/24.), np.log1p(edge_h/24.),
                            *(study == s for s in known[1:])))


def dynamics(z0, z1, t, h, study, tr, w, known):
    z, delta = z0[tr], z1[tr]-z0[tr]
    start, hours, s = t[tr], h[tr], study[tr]
    physical = hours/24.
    velocity = delta / physical[:, None]
    # Weight velocity errors by squared duration to compare errors in net
    # displacement. The two methods use the same rows, units, and loss weights.
    weighted = w * physical**2
    step = ridge(field_x(z,start+hours/2,hours,s,known), velocity, weighted, PENALTY)
    rows = np.vstack([field_x(z+u*delta, start+u*hours, hours, s, known) for u in U])
    fm = ridge(rows, np.tile(velocity,(len(U),1)), np.concatenate([q*weighted for q in QUAD]), PENALTY)
    return {"fm":fm, "step":step}


def advance(model, key, z, t, h, study, known, sub=4):
    duration = h[:, None]/24.
    if key == "step":
        return z + duration*apply(model,field_x(z,t+h/2,h,study,known))
    for j in range(sub):
        time = t+h*j/sub
        dz = apply(model,field_x(z,time,h,study,known))
        v = apply(model,field_x(z+duration*dz/(2*sub),time+h/(2*sub),h,study,known))
        z = z + duration*v/sub
    return z


def donor_map(first, last, g, s, t, h, split):
    donor = np.full(len(first), -1, dtype=int)
    buckets = np.column_stack((split[first],s[first],t[first],h[first],h[last])).astype(str)
    for key in np.unique(buckets, axis=0):
        ix = np.flatnonzero((buckets == key).all(axis=1))
        pools = np.unique(g[first[ix]])
        if len(pools) < 2:
            continue
        for n, pool in enumerate(pools):
            recipients = ix[g[first[ix]] == pool]
            others = ix[g[first[ix]] == pools[(n+1)%len(pools)]]
            donor[recipients] = np.resize(others,len(recipients))
    return donor


def primary_rmse(pred, y, pool):
    values = np.sqrt(np.mean((pred-y)**2,axis=1))
    return float(np.mean([values[pool==p].mean() for p in np.unique(pool)]))


def direct(x, y, tag, train, val, pool, trajectory):
    """Schedule-specific training references plus a shared, ridge-regularized slope."""
    refx, refy = np.empty_like(x), np.empty_like(y)
    refs = []
    for row in np.unique(tag,axis=0):
        mask = (tag == row).all(axis=1)
        ii = np.flatnonzero(mask & train)
        if not len(ii):
            raise ValueError(f"Direct schedule unsupported in training: {row}")
        w = balance(pool[ii], trajectory[ii])
        refx[mask], refy[mask] = w @ x[ii], w @ y[ii]
        refs.append((row,refx[ii[0]],refy[ii[0]]))
    x0, y0 = x-refx, y-refy
    w = balance(pool[train], trajectory[train])
    candidates = []
    for alpha in DIRECT_GRID:
        model = ridge(x0[train], y0[train], w, alpha)
        score = primary_rmse(refy[val]+apply(model,x0[val]),y[val],pool[val])
        candidates.append((score,alpha,model))
    _, alpha, mod = min(candidates,key=lambda q:q[0])
    params = dict(mod, penalty=np.array(alpha), tags=np.stack([a for a,b,c in refs]),
                  ref_x=np.stack([b for a,b,c in refs]), ref_y=np.stack([c for a,b,c in refs]),
                  validation_rmse=np.array([q[0] for q in candidates]))
    return refy+apply(mod,x0), refx, refy, params


@torch.inference_mode()
def decode(world, stats, native, device, batch):
    result = []
    for i in range(0,len(native),batch):
        z = torch.as_tensor(native[i:i+batch],dtype=torch.float32,device=device)
        result.append(stats.inverse(world.decode(z)).cpu().numpy())
    return np.vstack(result)


def main(args):
    a = Archive(str(args.edges),"endpoint")
    d = a.data
    if np.any(d["event"] != 0) or a.source_kind != "pretreatment":
        raise ValueError("Only measured natural edges are eligible")
    model, stats, values = extract(a,str(args.parent),args.device,args.batch)
    s,g,sp = d["background_id"],a.groups,a.splits
    t,h = np.asarray(d["source_time_hours"],float), np.asarray(d["elapsed_hours"],float)
    if not np.isfinite(t+h).all() or (h <= 0).any():
        raise ValueError("Finite positive physical intervals required")
    trajectory = d["trajectory_id"]
    tr = a.indices("train")
    if "source_canonical_donor_id" in d and "target_canonical_donor_id" in d:
        donors = {role:set(d["source_canonical_donor_id"][sp==role]) | set(d["target_canonical_donor_id"][sp==role])
                  for role in ("train","val","test")}
        if any(donors[x] & donors[y] for x,y in (("train","val"),("train","test"),("val","test"))):
            raise ValueError("Canonical donor identities overlap across partitions")
    known = np.unique(s[tr])
    # Train on all native latent coordinates. Repeated measurement of one
    # node as source and target shares its population's weight in calibration.
    pop_z = np.concatenate((values["source_z"][tr],values["target_z"][tr]))
    pop_y = np.concatenate((values["source_rna"][tr],values["target_rna"][tr]))
    pop_mask = np.concatenate((values["source_mask"][tr],values["target_mask"][tr]))
    study_nodes, pool_nodes = np.tile(s[tr],2), np.tile(g[tr],2)
    traj_nodes = np.tile(trajectory[tr],2)
    pop_ids = np.r_[a.sources[tr],a.target_ids[tr]]
    w = balance(study_nodes,pool_nodes,traj_nodes,pop_ids)
    mean = w @ pop_z
    scale = np.sqrt(w @ ((pop_z-mean)**2)); scale[scale < 1e-8] = 1.
    z0,z1 = [(values[side+"_z"]-mean)/scale for side in ("source","target")]
    step_weights = balance(s[tr],g[tr],trajectory[tr])
    fields = dynamics(z0,z1,t,h,s,tr,step_weights,known)
    weights = dict(latent_mean=mean, latent_scale=scale, train_rows=tr, study_levels=known,
                   physical_hours_per_unit=np.array(24.), ridge=np.array(PENALTY), direct_grid=np.array(DIRECT_GRID))
    for key,m in fields.items():
        store(weights,key,m)
    pair = np.array([(r[j], r[j+1]) for split in ("train","val","test")
                     for r in paths(a,split) for j in range(len(r)-1)])
    i,j = pair.T
    np.testing.assert_array_equal(a.target_ids[i],a.sources[j])
    np.testing.assert_allclose(t[i]+h[i],t[j],rtol=0,atol=1e-5)
    donor = donor_map(i,j,g,s,t,h,sp)
    out = dict(first=i,last=j,source_id=a.sources[i],mid_id=a.sources[j],end_id=a.target_ids[j],
               group_id=g[i],trajectory_id=trajectory[i],split=sp[i],background_id=s[i],
               start_hours=t[i],first_hours=h[i],second_hours=h[j],donor_window=donor,
               step_index=d["step_index"][i], feature_names=a.features)
    for key in ("source_donor_id","target_donor_id","source_canonical_donor_id","target_canonical_donor_id",
                "source_sample_id","target_sample_id","dataset_id"):
        if key in d and np.asarray(d[key]).shape == (a.n,):
            out[key] = d[key][j if key.startswith("target_") else i]
    latent_paths = {}
    for key, m in fields.items():
        def advance_edge(x,row,sub=4):
            return advance(m,key,x,t[row],h[row],s[row],known,sub)
        mid = advance_edge(z0[i],i)
        displaced = z0[i] + (mid[donor]-z0[i[donor]])
        displaced[donor < 0] = np.nan
        out[key+"_mid_z"] = mid
        latent_paths[key] = advance_edge(mid,j)
        latent_paths[key+"_skip"] = advance_edge(z0[i],j)
        latent_paths[key+"_restart"] = advance_edge(z0[j],j)
        latent_paths[key+"_swap"] = advance_edge(displaced,j)
        if key == "fm":
            for k in (2,8):
                latent_paths[f"fm_rk{k}"] = advance_edge(advance_edge(z0[i],i,k),j,k)
    out.update({k+"_end_z":v for k,v in latent_paths.items()})
    for key in ("truth","mid_truth","source","common","common_shift","direct_z","direct_rna",
                "fm_mid","step_mid","fm_decoder","step_decoder",*latent_paths):
        out[key] = np.full((len(i),a.genes),np.nan)
    report = {}
    for idx, study in enumerate(known):
        nodes = np.flatnonzero(study_nodes == study)
        axes = np.flatnonzero(pop_mask[nodes].all(axis=0))
        if not len(axes):
            raise ValueError(f"No shared measured training genes in {study}")
        val = np.flatnonzero(s[i] == study)
        a0,a1=i[val],j[val]
        raw0 = values["source_rna"][a0][:,axes]
        rawmid = values["source_rna"][a1][:,axes]
        y = values["target_rna"][a1][:,axes]
        if not np.isfinite(np.column_stack((raw0,rawmid,y))).all():
            raise ValueError(f"Missing held-out expression on the training-defined {study} panel")
        group, traj, split = g[a0], trajectory[a0], sp[a0]
        mask = np.ix_(val,axes)
        out["source"][mask],out["truth"][mask],out["mid_truth"][mask]=raw0,y,rawmid
        node_w = balance(pool_nodes[nodes],traj_nodes[nodes],pop_ids[nodes])
        reader = ridge((pop_z[nodes]-mean)/scale,pop_y[nodes][:,axes],node_w,PENALTY)
        tag = f"s{idx}"
        store(weights,tag+"_reader",reader)
        weights[tag+"_axes"] = axes
        for key, zz in latent_paths.items():
            out[key][mask] = apply(reader,zz[val])
        for key in fields:
            out[key+"_mid"][mask] = apply(reader,out[key+"_mid_z"][val])
            # D(mean z) scores the frozen decoder on the same mean coordinates;
            # it differs from mean(D(z_cell)) used by native population rollout.
            out[key+"_decoder"][mask] = decode(model,stats,latent_paths[key][val]*scale+mean,args.device,args.batch)[:,axes]
        schedule = np.column_stack((t[a0],h[a0],h[a1]))
        for key, x in (("direct_z",z0[a0]),("direct_rna",raw0)):
            pred, refx, ref, params = direct(x,y,schedule,split=="train",split=="val",group,traj)
            out[key][mask] = pred
            store(weights,tag+"_"+key,params)
        out["common"][mask] = ref
        out["common_shift"][mask] = raw0 + ref - refx
        report[str(study)] = {"axes":len(axes), "roles":{}}
        for role in ("train","val","test"):
            role_rows = split == role
            for which, subset in (("all",role_rows), ("D1_D2_D3",role_rows & (t[a0]==24) & (h[a0]==24) & (h[a1]==24))):
                if not subset.any():
                    continue
                unit = group[subset]; score = {}
                for key in ("source","common","common_shift","direct_z","direct_rna","fm_decoder","step_decoder",*latent_paths):
                    err = out[key][mask][subset] - y[subset]
                    supported = np.isfinite(err).all(axis=1)
                    if not supported.any():
                        continue
                    rmse = np.sqrt(np.mean(err[supported]**2,axis=1))
                    by_pool = {str(p):float(rmse[unit[supported]==p].mean()) for p in np.unique(unit[supported])}
                    score[key] = dict(mean=float(np.mean(list(by_pool.values()))),by_pool=by_pool,
                                      scored_windows=int(supported.sum()))
                report[str(study)]["roles"][role+"_"+which] = dict(windows=int(subset.sum()),pools=np.unique(unit).tolist(),scores=score)
    args.out.mkdir(parents=True,exist_ok=True)
    metadata = {k:v for k,v in d.items() if np.asarray(v).shape == (a.n,) and np.asarray(v).dtype.kind in "Uifu"}
    np.savez_compressed(args.out/"edges.npz",**values,**metadata,feature_names=a.features)
    np.savez_compressed(args.out/"predictions.npz",**out)
    np.savez_compressed(args.out/"weights.npz",**weights)
    summary = dict(parent_hash=file_hash(args.parent),archive_hash=file_hash(args.edges),n_edges=a.n,
                   genes=a.genes,latent_width=len(mean),groups=report,ordered_rna_names_sha256=hashlib.sha256(
                       "\n".join(map(str,a.features)).encode()).hexdigest(),
                   midpoint_measurement_max_latent_difference=float(np.max(np.abs(z1[i]-z0[j]))))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edges",type=Path,required=True)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=8)
    main(p.parse_args())
