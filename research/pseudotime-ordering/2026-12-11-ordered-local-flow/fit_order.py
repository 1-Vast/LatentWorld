"""Train a physically timed affine flow with a frozen, within-snapshot order prior."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiment import BUDGETS, realign, training_mask
from joint_encoder import balance, fit_direct, load_panel, sha256, summarize, swap_index, training_examples
from teacher import bags_from_edges


DIM = 8
STUDIES = ("Cuomo", "Jerber")
ARMS = ("none", "tangent", "shuffle", "ordered", "local_pca")
DAY_SCALE = 96.0


def latent_geometry(bags, meta, base):
    cov = base.cov * np.outer(base.scale, base.scale)
    axes = np.linalg.eigh(cov)[1][:, -DIM:]
    centers = []
    scales = []
    for study in STUDIES:
        train = [k for k, m in meta.items() if m[0] == study and m[3] == "train"]
        m = np.stack([bags[k].mean(0, dtype=float) @ axes for k in train])
        centers.append(m.mean(0))
        scales.append(m.var(0))
    scale = np.maximum(np.sqrt(np.mean(scales, axis=0)), 0.1)
    return axes / scale, np.array(centers) / scale


def edges_for_order(bags, meta, axes, centers, path):
    rng = np.random.default_rng(724)
    groups = []
    counts = {}
    for study_index, study in enumerate(STUDIES):
        with np.load(path / ("teacher_" + study + ".npz"), allow_pickle=False) as f:
            teacher = dict(f)
        tree = cKDTree(teacher["train_projection"])
        reference_rank = np.sort(teacher["root_dist"])
        for key in sorted(bags):
            label, _, _, split, time = meta[key]
            if label != study or split != "train":
                continue
            x = bags[key]
            if len(x) < 6:
                continue
            graph = ((x - teacher["mean"]) / teacher["scale"]) @ teacher["axes"]
            distance, reference = tree.query(graph, k=12)
            weights = np.exp(-np.square(distance / np.maximum(distance[:, -1:], 1e-12)))
            dist_root = np.sum(weights * teacher["root_dist"][reference], axis=1) / weights.sum(1)
            rank = np.searchsorted(reference_rank, dist_root) / len(reference_rank)
            _, local = cKDTree(graph).query(graph, k=6)
            pair = np.stack((np.repeat(np.arange(len(x)), 5), local[:, 1:].ravel()), axis=1)
            i, j = np.unique(np.sort(pair, axis=1), axis=0).T
            delta = rank[j] - rank[i]
            z = x @ axes - centers[study_index]
            length = np.linalg.norm(z[j] - z[i], axis=1)
            support = distance[:, -1] <= teacher["train_neighborhood_q95"]
            keep = np.flatnonzero(support[i] & support[j] & (np.abs(delta) >= 0.05) & (length > 1e-8))
            if len(keep) < 4:
                continue
            anchors = np.sort(rng.choice(keep, min(24, len(keep)), replace=False))
            midpoint = (z[i] + z[j]) / 2
            graph_midpoint = (graph[i] + graph[j]) / 2
            _, local_order = cKDTree(graph_midpoint[keep]).query(graph_midpoint[anchors], k=min(12, len(keep)))
            local_order = keep[local_order]
            chords = ((z[j] - z[i]) / np.maximum(length[:, None], 1e-8))[local_order]
            labels = np.sign(delta[local_order])
            covariance = chords.transpose(0, 2, 1) @ chords + 0.2 * np.eye(DIM)
            covector = np.linalg.solve(covariance, chords.transpose(0, 2, 1) @ labels[..., None])[..., 0]
            norm = np.linalg.norm(covector, axis=1)
            valid = norm > 1e-8
            if not valid.any():
                continue
            covector = covector[valid] / norm[valid, None]
            geometry = np.linalg.eigh(covariance[valid])[1][:, :, -1]
            sign = np.sign(covector[np.arange(len(covector)), np.abs(covector).argmax(1)])
            index = np.full(len(sign), study_index)
            groups.append(((study, float(time)), midpoint[anchors[valid]],
                           covector * sign[:, None], geometry, index, sign, rng.permutation(sign)))
            count = counts.setdefault(study, {}).setdefault(str(float(time)), {"bags": 0, "edges": 0})
            count["bags"] += 1
            count["anchors"] = count.get("anchors", 0) + len(sign)
            count["edges"] += len(keep)
    multipliers = [1 / (len(STUDIES) * len(counts[study]) * counts[study][str(time)]["bags"])
                   for (study, time), *_ in groups]
    weight = np.concatenate([np.full(len(row[1]), m / len(row[1])) for row, m in zip(groups, multipliers)])
    z, chord, geometry, study, sign, shuffled = (
        np.concatenate(v) for v in zip(*(row[1:] for row in groups)))
    assert np.isclose(weight.sum(), 1)
    return dict(z=z, chord=chord, geometry=geometry, study=study,
                sign=sign, shuffled=shuffled, weight=weight), counts


def pack_data(p, z):
    train = p.split == "train"
    edge = np.flatnonzero(train)
    i, j = p.first[train[p.first]], p.second[train[p.first]]
    _, uniq = np.unique(np.r_[p.source_id[edge], p.target_id[edge]], return_index=True)
    here = np.r_[p.source_id[edge], p.target_id[edge]][uniq]
    ids_in = np.r_[here, p.source_id[edge], p.source_id[i]]
    ids_out = np.r_[here, p.target_id[edge], p.target_id[j]]
    _, y, a, b, w = training_examples(p)
    hours = (a + b) * 24
    s = np.array([STUDIES.index(k) for k in np.r_[np.tile(p.study[edge], 2)[uniq], p.study[np.r_[edge, i]]]])
    case_hours, choices = np.unique(hours, return_inverse=True)
    physical = np.r_[p.time[edge], p.time[edge] + p.hours[edge]][uniq]
    target_times = np.r_[physical, p.time[edge] + p.hours[edge], p.time[j] + p.hours[j]]
    refs = {}
    aux = {k: (g, d) for k, g, d in zip(p.source_id, p.pool, p.donor)}
    aux.update({k: (g, d) for k, g, d in zip(p.target_id, p.pool, p.donor)})
    for u, label in enumerate(STUDIES):
        for t in np.unique(target_times[s == u]):
            ids = np.flatnonzero((s == u) & (target_times == t))
            _, unique = np.unique(ids_out[ids], return_index=True)
            key = ids_out[ids[unique]]
            pooled = np.array([aux[k] for k in key])
            refs[label, t] = balance(*pooled.T) @ np.stack([z[k] for k in key])
    return dict(start=np.stack([z[k] for k in ids_in]), stop=np.stack([z[k] for k in ids_out]),
                s=s, h=case_hours / DAY_SCALE, choice=choices, w=w, y=y,
                ref=np.stack([refs[STUDIES[u], t] for u, t in zip(s, target_times)])), refs


def matrix(rotation, factor, bias):
    generator = rotation - rotation.T - factor @ factor.T - 0.001 * torch.eye(DIM)
    top = torch.cat((generator, bias), dim=0)
    return torch.cat((top, torch.zeros((DIM + 2, 2))), dim=1)


def encode(x, s):
    return torch.cat((x, torch.nn.functional.one_hot(s, 2).to(x.dtype)), dim=1)


def tensor_dict(values):
    return {k: torch.as_tensor(v) for k, v in values.items()}


def fit(tr, graph, arm, gradient_ratio):
    d, g = tensor_dict(tr), tensor_dict(graph)
    rotation = torch.zeros((DIM, DIM), requires_grad=True)
    factor = (0.15 * torch.eye(DIM)).requires_grad_()
    bias = torch.zeros((2, DIM), requires_grad=True)
    theta = (rotation, factor, bias)
    begin = encode(d["start"], d["s"])
    graph_points = encode(g["z"], g["study"])
    scale = torch.clamp(d["y"].square().mean(), min=1e-3)

    def objective():
        M = matrix(*theta)
        exp = torch.matrix_exp(d["h"][:, None, None] * M)[d["choice"]]
        predicted = torch.bmm(begin[:, None], exp).squeeze(1)[:, :DIM]
        features = predicted - d["ref"]
        wt = features.T * d["w"]
        head = torch.linalg.solve(wt @ features + 0.01 * torch.eye(DIM), wt @ d["y"])
        residual = features @ head - d["y"]
        read_loss = ((d["w"] @ residual.square()).mean() +
                     0.01 * head.square().sum() / d["y"].shape[1]) / scale
        fit_loss = (d["w"] @ (predicted - d["stop"]).square()).mean()
        base = read_loss + 0.25 * fit_loss
        velocity = graph_points @ M[:, :DIM]
        speed = torch.sqrt(velocity.square().sum(1) + 1e-6)
        cos = (velocity * g["chord"]).sum(1) / speed
        tangent = 1 - cos.square()
        signed = cos * g["sign"]
        permuted = cos * g["shuffled"]
        if arm == "ordered":
            prior = torch.relu(-signed).square()
        elif arm == "shuffle":
            prior = torch.relu(-permuted).square()
        elif arm == "local_pca":
            prior = 1 - ((velocity * g["geometry"]).sum(1) / speed).square()
        else:
            prior = tangent
        return base, g["weight"] @ prior, M, head, signed, speed

    base, prior, *_ = objective()
    norm = lambda term: float(torch.sqrt(sum(v.square().sum() for v in torch.autograd.grad(
        term, theta, retain_graph=True))))
    initial_base, initial_prior = norm(base), norm(prior)
    assert initial_base > 0 and initial_prior > 0
    gain = 0.0 if arm == "none" else gradient_ratio * initial_base / initial_prior
    opt = torch.optim.LBFGS(theta, max_iter=150, tolerance_grad=1e-8, line_search_fn="strong_wolfe")
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        opt.zero_grad()
        base, prior, *_ = objective()
        loss = base + gain * prior
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        base, prior, M, head, signed, speed = objective()
        summary = dict(base=float(base), prior=float(prior), gain=gain, steps=calls,
                       initial_core_gradient=initial_base, initial_prior_gradient=initial_prior,
                       signed_cosine=float(g["weight"] @ signed),
                       agreement=float(g["weight"] @ (signed > 0).to(signed.dtype)),
                       speed=float(g["weight"] @ speed))
        return M.numpy(), head.numpy(), summary


def run(edges, geometry, teacher, out, gradient_ratio):
    from evaluate_order import score, direct_checks, test_overlap

    out.mkdir(parents=True, exist_ok=True)
    base = load_panel(edges, geometry)
    bags, meta = bags_from_edges(edges, geometry, base)
    axes, center = latent_geometry(bags, meta, base)
    z = {k: v.mean(0, dtype=float) @ axes - center[STUDIES.index(meta[k][0])] for k, v in bags.items()}
    graph, coverage = edges_for_order(bags, meta, axes, center, teacher)
    np.savez_compressed(out / "graph.npz", axes=axes, center=center, **graph)
    result = dict(coverage=coverage, gradient_ratio=gradient_ratio, inputs=dict(edges=sha256(edges), geometry=sha256(geometry),
                  teachers={s: sha256(teacher / ("teacher_" + s + ".npz")) for s in STUDIES}),
                  held_components=test_overlap(base), budgets={})
    for name, seed in BUDGETS.items():
        keep = training_mask(base, seed)
        p = realign(base, bags, meta, keep)
        tr, refs = pack_data(p, z)
        i, j = p.first, p.second
        arrays = dict(origin=np.stack([z[k] for k in p.source_id[i]]),
                      observed_cut=np.stack([z[k] for k in p.source_id[j]]),
                      cut_ref=np.stack([refs[s, t] for s, t in zip(p.study[j], p.time[j])]),
                      end_ref=np.stack([refs[s, t] for s, t in zip(p.study[j], p.time[j] + p.hours[j])]),
                      study=p.study[i], split=p.split[i], pool=p.pool[i], donor=p.donor[i],
                      a=p.hours[i] / DAY_SCALE, b=p.hours[j] / DAY_SCALE,
                      truth=p.yt[j], cut_truth=p.ys[j],
                      cut_rna_ref=p.source_ref[j], end_rna_ref=p.target_ref[j])
        own, peer, weight = swap_index(p)
        arrays.update(swap_own=own, swap_peer=peer, swap_weight=weight)
        fit_scores, results = {}, {}
        for arm in ARMS:
            M, head, fit_scores[arm] = fit(tr, graph, arm, gradient_ratio)
            values, losses = score(arrays, M, head, (own, peer, weight))
            results[arm] = summarize(p, losses)
            arrays.update({arm + "_" + key: val for key, val in values.items()},
                          **{arm + "_M": M, arm + "_head": head})
        direct, controls = direct_checks(p)
        arrays.update(direct)
        np.savez_compressed(out / (name + ".npz"), **arrays)
        result["budgets"][name] = dict(fit=fit_scores, scores={**results, **controls},
                                        donors=len(np.unique(p.donor[keep])),
                                        fit_windows=int(np.count_nonzero(p.split[i] == "train")))
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("edges", "geometry", "teacher", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--gradient-ratio", type=float, choices=(0.2, 0.6), default=0.2)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
