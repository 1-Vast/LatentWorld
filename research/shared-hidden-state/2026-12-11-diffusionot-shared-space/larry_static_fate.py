"""Compare LARRY branch fate with static and chronological training graphs."""
import argparse
from hashlib import sha256
import json

import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from sklearn.neighbors import NearestNeighbors

from larry import HERE, SOURCE_DIR, TYPES, emp_fate, encode, folds, load
from larry_expression import extract


def lineage_edges(clones, strength):
    order = np.argsort(clones, kind="stable")
    values = clones[order]
    groups = np.split(order, 1 + np.flatnonzero(values[1:] != values[:-1]))
    i, j, v = [], [], []
    for group in groups:
        n = len(group)
        if n <= 1:
            continue
        off_diagonal = ~np.eye(n, dtype=bool).ravel()
        i.extend(np.repeat(group, n)[off_diagonal])
        j.extend(np.tile(group, n)[off_diagonal])
        v.extend(np.full(n * (n - 1), strength / (n - 1)))
    return csr_matrix((v, (i, j)), shape=(len(clones), len(clones)))


def fit_static_graph(x, terminal, labels, k, stages=None, clones=None):
    """Undirected graph on training cells. Propagate fixed terminal labels by harmonic averaging."""
    k = min(k, len(x) - 1)
    neighbor = NearestNeighbors(n_neighbors=k + 1).fit(x)
    distance, index = neighbor.kneighbors(x)
    offsets = np.arange(len(x))[:, None]
    usable = index != offsets
    bandwidth = max(float(np.median(distance[:, -1])), 1e-4)
    bandwidth2 = bandwidth ** 2
    weights = np.exp(-np.minimum(distance ** 2 / (2 * bandwidth2), 27.))
    graph = csr_matrix((weights[usable], (np.broadcast_to(offsets, index.shape)[usable], index[usable])),
                       shape=(len(x), len(x)))
    graph = graph.maximum(graph.T).tocsr()
    encoded = np.eye(len(TYPES))[labels]
    priors = encoded.mean(0)
    transient = ~terminal

    def harmonic(adjacency):
        fate = np.broadcast_to(priors, (len(x), len(TYPES))).copy()
        fate[terminal] = encoded
        degree = np.asarray(adjacency.sum(1)).ravel()
        isolated = degree == 0
        adjacency = adjacency + diags(isolated.astype(float))
        degree[isolated] = 1
        transition = adjacency[transient, :].multiply(1 / degree[transient, None]).tocsr()
        # Reset with small probability to the training-arm terminal prior.
        s = .995
        rhs = s * (transition[:, terminal] @ encoded) + (1 - s) * priors
        fate[transient] = spsolve(eye(sum(transient), format="csc") - s * transition[:, transient], rhs)
        np.testing.assert_allclose(fate.sum(1), 1, atol=1e-8)
        assert np.min(fate) >= -1e-10
        return fate

    def forward(adjacency):
        edges = adjacency.tocoo()
        keep = stages[edges.col] >= stages[edges.row]
        return csr_matrix((edges.data[keep], (edges.row[keep], edges.col[keep])), shape=edges.shape)

    estimates = {"graph_static": harmonic(graph)}
    if stages is not None:
        typical = float(np.median(np.asarray(graph.sum(1)).ravel()))
        linked_graph = graph + lineage_edges(clones, typical)
        shuffled = clones.copy()
        rng = np.random.default_rng(10159)
        for stage in np.unique(stages):
            if stage > 0:
                selected = np.flatnonzero(stages == stage)
                shuffled[selected] = rng.permutation(clones[selected])
        scrambled_graph = graph + lineage_edges(shuffled, typical)
        estimates.update({
            "graph_time_ordered": harmonic(forward(graph)),
            "graph_lineage_undirected": harmonic(linked_graph),
            "graph_lineage_forward": harmonic(forward(linked_graph)),
            "graph_shuffled_lineage_undirected": harmonic(scrambled_graph),
        })
    endpoint = NearestNeighbors(n_neighbors=min(k, sum(terminal))).fit(x[terminal])

    def query(knn, cell, outcome, drop_extra=False):
        distances, nearby = knn.kneighbors(cell)
        if drop_extra:
            distances, nearby = distances[:, :k], nearby[:, :k]
        similarity = np.exp(-(distances ** 2 - distances[:, :1] ** 2) / (2 * bandwidth2))
        similarity /= similarity.sum(1, keepdims=True)
        return np.einsum("nk,nkf->f", similarity, outcome[nearby]) / len(cell)

    def predict(cells):
        return {**{name: query(neighbor, cells, fate, True) for name, fate in estimates.items()},
                "terminal_neighbors": query(endpoint, cells, encoded)}

    return predict


def graph_folds(data, encoding, k, lineage=False):
    candidate = sorted(c for c, phase in data.groups if phase == 0 and (c, 2) in data.groups and (c, 4) in data.groups)
    segments = np.array_split(sorted(candidate, key=lambda c: sha256(f"larry-v1-{c}".encode()).digest()), 5)
    results, split_support = {}, []
    for part, held in enumerate(segments):
        train = (data.codes >= 0) & ~np.isin(data.codes, held)
        start = data.stages[0][train[data.stages[0]]]
        x = encode(data, train, start, encoding)
        for arm in range(2):
            cut = data.stages[1 + 2 * arm]
            end = data.stages[2 + 2 * arm]
            observed = [start, cut[train[cut]], end[train[end]]]
            training = np.concatenate(observed)
            is_terminal = np.isin(training, end)
            assert train[training].all()
            stages = np.repeat(np.arange(3), [len(v) for v in observed]) if lineage else None
            query = fit_static_graph(x[training], is_terminal, data.names[training[is_terminal]], k,
                                     stages, data.codes[training])
            split_support.append({"fold": part, "arm": arm, "training_cells": len(training),
                                  "training_terminal_cells": int(sum(is_terminal)), "held_clones": len(held)})
            for c in held:
                initial = x[data.groups[c, 0]]
                truth = emp_fate(data, data.groups[c, 2 + 2 * arm])
                results[int(c), arm] = {"truth": truth, **query(initial)}
    return results, split_support


def metrics(static, trajectory):
    rng = np.random.default_rng(81434)
    groups = sorted({c for c, _ in static})
    dynamic = ("linked_diffusion", "linked_deterministic", "direct", "common")
    traced = {(c, a, name): prediction for c, a, _, name, _, prediction, *_ in trajectory if name in dynamic}
    targets = np.stack([[static[c, a]["truth"] for a in (0, 1)] for c in groups])
    predictions = {
        name: np.stack([[static[c, a][name] for a in (0, 1)] for c in groups])
        for name in static[groups[0], 0] if name != "truth"
    }
    for name in dynamic:
        predictions[name] = np.stack([[traced[c, a, name] for a in (0, 1)] for c in groups])
    contrast = {name: (p[:, 1] - p[:, 0]) - (targets[:, 1] - targets[:, 0])
                for name, p in predictions.items()}
    contrast["zero_branch"] = targets[:, 0] - targets[:, 1]
    draws = rng.integers(0, len(groups), size=(4000, len(groups)))
    boot_rmse = {n: np.sqrt(np.mean(v[draws] ** 2, axis=(1, 2))) for n, v in contrast.items()}
    summary = {}
    references = {"graph": "graph_static", "zero": "zero_branch", "deterministic": "linked_deterministic"}
    if "graph_lineage_undirected" in contrast:
        references["lineage_undirected"] = "graph_lineage_undirected"
    for name, residual in contrast.items():
        summary[name] = {
            "terminal_fate_rmse": float(np.sqrt(np.mean((predictions[name] - targets) ** 2)))
            if name in predictions else None,
            "branch_rmse": float(np.sqrt(np.mean(residual ** 2))),
            "centered_branch_rmse": float(np.sqrt(np.mean((residual - residual.mean(0)) ** 2))),
            **{f"rmse_difference_vs_{label}_95pct_clone_bootstrap": np.quantile(
                boot_rmse[name] - boot_rmse[ref], [.025, .975]).tolist() for label, ref in references.items()},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lineage", action="store_true", help="Add graph variants with training clone edges")
    args = parser.parse_args()
    raw = load()
    receipt = json.loads((SOURCE_DIR / "larry-source.json").read_text())
    raw.coords, genes, digest = extract(raw, receipt)
    out = {"sha256": {**raw.digests, "expression": digest}, "genes": genes, "encodings": {}}
    for encoding in ("pca_d2", "pca_all"):
        dyn = folds(raw, encoding=encoding)
        runs = {}
        for k in (15, 30):
            static, support = graph_folds(raw, encoding, k, lineage=args.lineage)
            runs[str(k)] = {"support": support, "metrics": metrics(static, dyn)}
            print(encoding, k, {name: round(value["branch_rmse"], 5)
                                for name, value in runs[str(k)]["metrics"].items()}, flush=True)
        out["encodings"][encoding] = runs
    filename = "larry_lineage_graph_scores.json" if args.lineage else "larry_static_fate_scores.json"
    (HERE / filename).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
