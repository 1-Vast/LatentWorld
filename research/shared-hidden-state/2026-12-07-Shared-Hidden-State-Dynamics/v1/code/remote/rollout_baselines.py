"""Compare CPU persistence, train-common displacement, recurrent and direct Ridge."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from prepare import digest, save
from probe import ALPHAS, Ridge, fit_projection, grouped, load, mean_losses, time_key, weights


def construct(edges, clouds, masks, embedded):
    tracks = defaultdict(list)
    for r in edges:
        tracks[r["trajectory_id"]].append(r)
    rows = []
    for items in tracks.values():
        items.sort(key=lambda r: r["source_time_hours"])
        for k, entry in enumerate(items):
            for horizon in range(1, min(3, len(items) - k) + 1):
                path = items[k:k+horizon]
                assert all(a["target_id"] == b["source_id"] for a,b in zip(path,path[1:]))
                pid, tid = entry["source_id"], path[-1]["target_id"]
                rows.append(dict(start=pid, end=tid, role=entry["role"], group=entry["group_id"],
                                 component=entry["component"], trajectory=entry["trajectory_id"], horizon=horizon,
                                 study=entry["background_id"], path=[list(time_key(r)) for r in path],
                                 edge=entry["edge_index"], final_edge=path[-1]["edge_index"]))
    starts = np.stack([clouds[r["start"]].mean(0, dtype=float) for r in rows])
    targets = np.stack([clouds[r["end"]].mean(0, dtype=float) for r in rows])
    observed = np.stack([masks[r["start"]] & masks[r["end"]] for r in rows])
    start_latent = np.stack([embedded[r["start"]].mean(0) for r in rows])
    end_latent = np.stack([embedded[r["end"]].mean(0) for r in rows])
    return rows, starts, targets, observed, start_latent, end_latent


def schedule(path, keys):
    return np.concatenate([np.array([path[step] == list(k) for k in keys], dtype=float)
                           if step < len(path) else np.zeros(len(keys)) for step in range(3)])


def main(a):
    _, _, edges, clouds, masks = load(a.manifest, a.historical)
    train_ids = {r[k] for r in edges if r["role"] == "fit" for k in ("source_id", "target_id")}
    encoded = None
    if a.embeddings:
        with np.load(a.embeddings, allow_pickle=False) as z:
            assert z["manifest_hash"].item() == digest(a.manifest)
            encoded = {str(pid): vectors[:len(clouds[str(pid)])] for pid, vectors in zip(z["population_ids"], z["x"])
                       if str(pid) in clouds}
    embedded, _ = fit_projection(clouds, masks, train_ids, 16, None, encoded)
    rows, start, target, observed, initial, final = construct(edges, clouds, masks, embedded)
    role = np.array([r["role"] for r in rows])
    groups = np.array([[r["group"], r["trajectory"]] for r in rows])
    horizon = np.array([r["horizon"] for r in rows])
    keys = sorted({time_key(r) for r in edges if r["role"] == "fit"})
    known = np.asarray([all(tuple(k) in keys for k in row["path"]) for row in rows])
    sched = np.stack([schedule(r["path"], keys) for r in rows])
    train, val = role == "fit", role == "development"
    leg = train & (horizon == 1)
    scope = defaultdict(list)
    for i in np.flatnonzero(leg):
        scope[tuple(rows[i]["path"][0])].append(i)
    mean_change = {key: np.average(target[ix]-start[ix], axis=0, weights=weights(groups[ix])) for key, ix in scope.items()}
    predictions = dict(T0=start, T1=start+np.stack([sum((mean_change.get(tuple(k), np.zeros(start.shape[1]))
                                                     for k in r["path"]), np.zeros(start.shape[1])) for r in rows]))
    fits = {}
    common_fit = json.loads(a.lock.read_text()) if a.lock else {}
    for arm in ("T2", "TD"):
        chosen = []
        for alpha in (common_fit[arm]["alpha"],) if a.lock else ALPHAS:
            if arm == "T2":
                basis = len(keys)
                # One shared recurrent map predicts next latent and observed-space displacement together.
                est = Ridge(np.c_[sched[leg,:basis], initial[leg]], np.c_[final[leg], target[leg]-start[leg]],
                            groups[leg], alpha, basis)
                state, prediction = initial.copy(), start.copy()
                for index in range(3):
                    take = horizon > index
                    payload = est(np.c_[sched[take, index*basis:(index+1)*basis], state[take]])
                    state[take] = payload[:, :initial.shape[1]]
                    prediction[take] += payload[:, initial.shape[1]:]
            else:
                est = Ridge(np.c_[sched[train], initial[train]], target[train]-start[train], groups[train],
                            alpha, sched.shape[1])
                prediction = start + est(np.c_[sched, initial])
            take = val & known
            loss = grouped(mean_losses(prediction, target, observed)[take], groups[take])
            chosen.append((loss, alpha, prediction))
        _, selected, predictions[arm] = min(chosen, key=lambda item: (item[0], item[1]))
        fits[arm] = {"alpha":selected, "labels_seen":int(leg.sum() if arm == "T2" else train.sum())}
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out/"configs.json", fits)
    result = {}
    detail = []
    losses = {arm: mean_losses(pred, target, observed) for arm, pred in predictions.items()}
    for split in ("development", "historical_dev"):
        result[split] = {}
        for study in ("Cuomo", "Jerber"):
            for h in (1, 2, 3):
                all_rows = (role == split) & (horizon == h) & np.array([r["study"] == study for r in rows])
                take = all_rows & known
                if not take.any():
                    continue
                result[split][f"{study}_h{h}"] = dict(paths=int(take.sum()), eligible_paths=int(all_rows.sum()),
                      cultures=len(set(groups[take, 0])), delta_rmse={arm: grouped(
                      loss[take], groups[take])**0.5 for arm,loss in losses.items()})
                for i in np.flatnonzero(take):
                    for arm, loss in losses.items():
                        detail.append(dict(role=split, study=study, culture=groups[i,0], trajectory=groups[i,1],
                                           horizon=h, start_edge=rows[i]["edge"], final_edge=rows[i]["final_edge"],
                                           arm=arm, mse=float(loss[i]), genes=int(observed[i].sum())))
    save(a.out/"scores.json", result)
    save(a.out/"rows.json", rows)
    np.savez_compressed(a.out/"predictions.npz", source=start.astype("f4"), target=target.astype("f4"), mask=observed,
                        support=known, **{arm: pred.astype("f4") for arm,pred in predictions.items()})
    with (a.out/"metrics_by_group.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--embeddings",type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--historical",action="store_true")
    a = p.parse_args()
    if a.historical and not a.lock:
        p.error("--historical requires a previously frozen fit configuration")
    main(a)
