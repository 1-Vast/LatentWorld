"""Evaluate static masked RNA on held Xenium slides using real triangle distances."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits


def triangles(coords, local_ids, rng):
    dist, ids = cKDTree(coords).query(coords[local_ids], k=9)
    mask = ids != local_ids[:, None]
    assert np.all(mask.sum(1) == 8)
    nn = ids[mask].reshape(-1, 8)
    radius = dist[mask].reshape(-1, 8)
    d1, d2, r8 = radius[:, [0, 1, 7]].T
    assert min(d1) > 0
    a = coords[nn[:, 0]] - coords[local_ids]
    b = coords[nn[:, 1]] - coords[local_ids]
    edge = np.linalg.norm(a - b, axis=1)
    width = (d1 + d2 + edge) / 2
    # Validate the widths directly on rotated and translated triplets.
    pts = np.stack((coords[local_ids], coords[nn[:, 0]], coords[nn[:, 1]]), axis=1)
    rotated = pts @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [240.0, -50.0]
    perimeters = np.linalg.norm(rotated - np.roll(rotated, 1, axis=1), axis=2).sum(1)
    np.testing.assert_allclose(perimeters / 2, width, rtol=1e-10)
    angle = np.sum(a * b, axis=1) / (d1 * d2)
    groups = 4 * np.digitize(r8, np.quantile(r8, [0.25, 0.5, 0.75])) + np.digitize(
        d2, np.quantile(d2, [0.25, 0.5, 0.75])
    )
    wrong = angle.copy()
    for key in np.unique(groups):
        members = rng.permutation(np.flatnonzero(groups == key))
        wrong[members] = angle[np.roll(members, 1)]
    fake = np.sqrt(np.maximum(0.0, d1**2 + d2**2 - 2 * d1 * d2 * wrong))
    assert np.all(fake >= d2 - d1 - 1e-9) and np.all(fake <= d2 + d1 + 1e-9)
    radial = np.column_stack((d1, d2, 8 / (np.pi * r8**2)))
    extra = np.column_stack((d2 / r8, edge, width, fake))
    return radial, extra, nn, np.max(abs(perimeters / 2 - width))


def standard(x, train):
    v = x[train]
    return (x - v.mean(0)) / np.maximum(v.std(0), 1e-8)


def score(path, out):
    gen = np.random.default_rng(7)
    with h5py.File(path) as h:
        codes = h["obs/library_key/codes"][:]
        names = h["obs/library_key/categories"][:].astype(str)
        gene = h["var/_index"][:].astype(str)
        coords = np.column_stack((h["obs/x"][:], h["obs/y"][:]))
        assert all(np.array_equal(h["obs/" + c][:], h["obs/" + c + "_centroid"][:]) for c in "xy")
        mat = h["X"]
        row = csr_matrix(
            (mat["data"][:], mat["indices"][:], mat["indptr"][:]), shape=tuple(mat.attrs["shape"])
        )
    hidden = np.sort(gen.choice(len(gene), len(gene) // 5, replace=False))
    visible = np.setdiff1d(np.arange(len(gene)), hidden)
    errors, centers, labels, radials, extras, neighbors = [], [], [], [], [], []
    for index, name in sorted(enumerate(names), key=lambda item: item[1]):
        all_ids = np.flatnonzero(codes == index)
        ordered = gen.permutation(all_ids)
        n = min(4000, len(ordered) // 2)
        ids = ordered[n : 2 * n]
        local = np.searchsorted(all_ids, ids)
        radial, extra, nn, diff = triangles(
            coords[all_ids], local, np.random.default_rng(59 + index)
        )
        centers.extend(ids)
        radials.extend(radial)
        extras.extend(extra)
        neighbors.extend(all_ids[nn[:, :2]])
        labels.extend([name] * n)
        errors.append(float(diff))
    centers = np.array(centers)
    labels, radial, extra = np.array(labels), np.array(radials), np.array(extras)
    raw = row[centers].toarray().astype(float)
    depth = raw[:, visible].sum(1)
    expr = np.log1p(1000 * raw / np.maximum(1, depth[:, None]))
    target = expr[:, hidden]
    own = np.column_stack((expr[:, visible], np.log1p(depth)))
    methods = ("self", "radial_density", "extra_radius", "third_edge", "mean_width", "wrong_edge")
    loss = np.zeros((len(centers), len(methods)))
    scores, normal_diff = {}, []
    for name in sorted(names):
        test = labels == name
        train = ~test
        nuisance = np.column_stack((np.ones(len(labels)), radial))
        residual = extra - nuisance @ np.linalg.lstsq(nuisance[train], extra[train], rcond=None)[0]
        extra_z = standard(residual, train)
        normal_diff.append(float(np.max(np.abs(extra_z[:, 1] - extra_z[:, 2]))))
        assert normal_diff[-1] < 1e-8
        x = standard(own, train)
        r = np.column_stack((x, standard(radial, train)))
        data = [x, r] + [np.column_stack((r, c)) for c in extra_z.T]
        mu = target[train].mean(0)
        for i, features in enumerate(data):
            tx = features[train]
            beta = np.linalg.solve(
                tx.T @ tx + 0.01 * len(tx) * np.eye(tx.shape[1]), tx.T @ (target[train] - mu)
            )
            pred = features[test] @ beta + mu
            loss[test, i] = np.square(pred - target[test]).sum(1)
        scores[name] = dict(zip(methods, np.sqrt(loss[test].mean(0) / len(hidden))))
    obj = dict(
        scores=scores,
        mean={key: float(np.mean([v[key] for v in scores.values()])) for key in methods},
        data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        hidden_genes=gene[hidden].tolist(),
        rows={str(k): int((labels == k).sum()) for k in names},
        median_width_um={str(k): float(np.median(extra[labels == k, 2])) for k in names},
        max_rotation_translation_difference_um=max(errors),
        max_standardized_residual_difference=max(normal_diff),
    )
    np.savez_compressed(
        out / "held.npz",
        centers=centers,
        neighbors=neighbors,
        section=labels,
        radial=radial,
        extras=extra,
        methods=np.array(methods),
        sum_squared_error=loss,
    )
    (out / "scores.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {k: v for k, v in obj.items() if k not in ("hidden_genes", "data_sha256")}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("h5ad", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        score(args.h5ad, args.out)
