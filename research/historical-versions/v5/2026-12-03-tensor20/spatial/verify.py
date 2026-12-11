"""Check centroid identities, exact Euclidean widths and each archived held-out score."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.neighbors import BallTree


def check(path, output):
    scores = json.loads((output / "scores.json").read_text(encoding="utf8"))
    source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert source_sha == scores["data_sha256"]
    with np.load(output / "held.npz") as a:
        centers, neighbors = a["centers"], a["neighbors"]
        radial, extra = a["radial"], a["extras"]
        labels, methods, loss = a["section"], a["methods"], a["sum_squared_error"]
    with h5py.File(path) as h:
        coords = np.stack([h["obs/" + c + "_centroid"][:] for c in "xy"], axis=1)
        sections = h["obs/library_key/categories"][:].astype(str)[h["obs/library_key/codes"][:]]
    assert len(np.unique(centers)) == len(centers)
    expected = coords[neighbors] - coords[centers, None]
    d1, d2 = np.sqrt(np.einsum("ijk,ijk->ij", expected, expected)).T
    d12 = np.hypot(*(expected[:, 0] - expected[:, 1]).T)
    width = 0.5 * (d1 + d2 + d12)
    delta = max(
        float(np.max(np.abs(width - extra[:, 2]))), float(np.max(np.abs(d12 - extra[:, 1])))
    )
    assert delta < 1e-9
    extrema = []
    for name in np.unique(labels):
        use = labels == name
        all_ids = np.flatnonzero(sections == name)
        dist, idx = BallTree(coords[all_ids]).query(coords[centers[use]], k=9)
        assert np.array_equal(centers[use], all_ids[idx[:, 0]])
        # If equal-distance neighbors tie, their ordering has no geometric significance.
        assert np.array_equal(
            np.sort(neighbors[use], axis=1), np.sort(all_ids[idx[:, 1:3]], axis=1)
        )
        np.testing.assert_allclose(radial[use, :2], dist[:, 1:3])
        np.testing.assert_allclose(radial[use, 2], 8 / (np.pi * dist[:, 8] ** 2))
        for j, method in enumerate(methods):
            recomputed = float(
                np.sqrt(
                    np.sum(loss[use, j], dtype=np.longdouble)
                    / (use.sum() * len(scores["hidden_genes"]))
                )
            )
            extrema.append(abs(recomputed - scores["scores"][name][method]))
    assert max(extrema) < 1e-12
    report = dict(
        centers_relocated=len(centers),
        neighbor_edges_checked=int(neighbors.size),
        center_wise_scores_checked=int(loss.size),
        section_scores_recomputed=len(extrema),
        source_sha256=source_sha,
        max_physical_edge_or_width_difference_um=delta,
        max_abs_held_section_rmse_error=max(extrema),
    )
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("h5ad", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    check(args.h5ad, args.out)
