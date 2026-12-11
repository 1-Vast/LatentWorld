"""Matched first-step tuning on a shared neural population flow. Run on the training server."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run import Data, Field, DEVICE, LEVELS, assignment, balance, tensor


def quantiles(cloud):
    return torch.quantile(cloud, tensor(LEVELS), dim=1).permute(1, 2, 0)


def frozen_field(checkpoint, config=(False, False, False)):
    field = Field(*config).to(DEVICE)
    field.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    return field.eval().requires_grad_(False)


def tune(data, base, mode, seed):
    student = copy.deepcopy(base).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.0003)
    pairs = data.pairs[data.role[data.pairs[:, 0]] == "train"]
    i, j = pairs.T
    weights = balance(data.study[i], data.group[i])
    rng = np.random.default_rng(seed)
    if mode == "midpoint":
        target = tensor(data.q["source"][j].reshape(-1, 32, 5))
    elif mode == "future":
        target = tensor(data.q["target"][j].reshape(-1, 32, 5))
    else:
        with torch.no_grad():
            target = quantiles(base.advance(data.x[j], data.clock(j), data.noise) * data.scale)
    for _ in range(160):
        k = rng.choice(len(i), 16, p=weights)
        mid = student.advance(data.x[i[k]], data.clock(i[k]), data.noise)
        query = mid if mode == "midpoint" else base.advance(mid, data.clock(j[k]), data.noise)
        loss = (quantiles(query * data.scale)[:, ::2] - target[k, ::2]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return student.eval().requires_grad_(False)


def windows(archive):
    with np.load(archive) as f:
        paths = []
        for tid in np.unique(f["trajectory_id"]):
            rows = np.flatnonzero(f["trajectory_id"] == tid)
            rows = rows[np.argsort(f["step_index"][rows])]
            assert np.array_equal(f["target_id"][rows[:-1]], f["source_id"][rows[1:]])
            paths.append(rows)
    return paths


def add_external(data, archive):
    offset = len(data.role)
    with np.load(archive) as f:
        for name, key in (("study", "background_id"), ("group", "group_id"), ("role", "split")):
            setattr(data, name, np.concatenate((getattr(data, name), f[key])))
        for name, key in (("t", "source_time_hours"), ("h", "elapsed_hours")):
            setattr(data, name, np.r_[getattr(data, name), f[key] / 24])
        for side, key in (("source", "x"), ("target", "y")):
            assert f[side + "_observed"][:, data.genes].all()
            cloud = f[side + "_x"][:, :, data.genes]
            assert f[side + "_valid"].all() and cloud.shape[1] == 64
            setattr(data, key, torch.cat((getattr(data, key), tensor(cloud) / data.scale)))
            q = np.quantile(cloud, LEVELS, axis=1).transpose(1, 2, 0)
            data.q[side] = np.concatenate((data.q[side], q.reshape(-1, 160)))
    return [p + offset for p in windows(archive)]


def grouped(errors, groups):
    means = {str(g): float(errors[groups == g].mean()) for g in np.unique(groups)}
    return {"mean": float(np.mean(list(means.values()))), "groups": means}


@torch.no_grad()
def evaluate(data, rows, cohort, student, continuers, direct, prefix, arrays):
    first, last = rows[:, 0], rows[:, -1]
    groups = data.group[first]
    origin = data.x[first]
    truth = data.q["target"][last].reshape(-1, 32, 5)
    mid = student.advance(origin, data.clock(first), data.noise)
    model_ref = "Cuomo" if cohort == "HUES8_S5" else cohort
    neutral, owners, mismatched = [], [], []
    initial_np = origin.cpu().numpy()
    deltas = (mid - origin).cpu().numpy()
    for n, i in enumerate(first):
        ref = (data.role == "train") & (data.study == model_ref) & (data.t == data.t[i]) & (data.h == data.h[i])
        assert ref.any()
        neutral.append(origin[n] + (data.y[ref].mean(1) - data.x[ref].mean(1)).mean(0))
        peers = np.flatnonzero((data.t[first] == data.t[i]) & (groups != groups[n]) &
                               (data.h[rows] == data.h[rows[n]]).all(1))
        assert len(peers)
        for p in peers:
            owners.append(n)
            mismatched.append(initial_np[n] + deltas[p][assignment(initial_np[n], initial_np[p])])
    owners = np.asarray(owners)
    result = {}
    def score(name, cloud, swap=False):
        pred = quantiles(cloud * data.scale).cpu().numpy()
        arrays[prefix + "/" + name] = pred
        result[name] = {}
        for query, mask in (("all", slice(None)), ("tuned", slice(None, None, 2)), ("reserved", slice(1, None, 2))):
            err = np.sqrt(np.mean((pred[:, mask] - (truth[owners] if swap else truth)[:, mask])**2, axis=(1, 2)))
            if swap:
                err = np.array([err[owners == n].mean() for n in range(len(rows))])
            result[name][query] = grouped(err, groups)
    arrays[prefix + "/truth"] = truth
    arrays[prefix + "/rows"] = rows
    arrays[prefix + "/swap_owner"] = owners
    arrays[prefix + "/group"] = groups
    score("persist", origin)
    if rows.shape[1] == 2:
        score("direct", direct.advance(origin, data.clock(first, data.h[rows].sum(1)), data.noise))
    for reader, net in continuers.items():
        for name, start in (("own", mid), ("skip", torch.stack(neutral)),
                            ("swap", tensor(np.stack(mismatched))), ("measured", data.x[rows[:, 1]])):
            z = start
            for ix in rows.T[1:]:
                z = net.advance(z, data.clock(ix[owners] if name == "swap" else ix), data.noise)
            score(reader + "/" + name, z, name == "swap")
    return result


def main(archive, external, prior, out):
    out.mkdir(exist_ok=True, parents=True)
    data = Data(archive)
    config = json.loads((prior / "summary.json").read_text())
    base = frozen_field(prior / "cell_roll_open.pt")
    direct = {}
    from run import ROUNDS
    for cohort in ("Cuomo", "Jerber"):
        assert config[cohort]["open_val"]["winner"] == "cell_roll"
        name = config[cohort]["direct_val"]["winner"]
        cfg = next(r for r in ROUNDS if r[0] == name)
        direct[cohort] = frozen_field(prior / (name + "_direct.pt"), (cfg[1], cfg[5], cfg[6]))
    candidates = {"frozen": base}
    for seed in (101, 202):
        for name in ("midpoint", "teacher", "future"):
            key = f"{name}_{seed}"
            candidates[key] = tune(data, base, name, seed)
            torch.save(candidates[key].state_dict(), out / (key + ".pt"))
    paths = windows(archive) + add_external(data, external)
    result = {}
    for key, model in candidates.items():
        arrays = {"genes": data.genes}
        result[key] = {}
        for study in ("Cuomo", "Jerber", "HUES8_S5"):
            for depth in (2, 3):
                rows = [p[k:k+depth] for p in paths if data.role[p[0]] == "test" and data.study[p[0]] == study
                        for k in range(len(p) - depth + 1)]
                if not rows:
                    continue
                rows = np.stack(rows)
                tag = f"{study}/{depth}"
                result[key][tag] = evaluate(data, rows, study, model, {"frozen":base, "shared":model},
                                             direct.get(study, direct["Cuomo"]), tag, arrays)
        np.savez_compressed(out / (key + ".npz"), **arrays)
    (out / "summary.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("archive", "external", "prior", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.archive, args.external, args.prior, args.out)
