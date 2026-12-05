"""Frozen leave-section-out static reconstruction, with graph audits."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad"


def column(field):
    if isinstance(field, h5py.Dataset):
        value = field[:]
        return value.astype(str) if value.dtype.kind in "OSU" else value
    categories = field["categories"][:].astype(str)
    codes = field["codes"][:]
    return categories[codes]


def rewire(edges, rng, labels=None):
    graph = edges.copy()
    for _ in range(4):
        for slot in range(graph.shape[1]):
            order = rng.permutation(len(graph))
            if labels is None:
                groups = [order]
            else:
                tags = labels[graph[:, slot]]
                order = order[np.argsort(tags[order], kind="stable")]
                groups = np.split(order, np.flatnonzero(np.diff(tags[order])) + 1)
            for group in groups:
                a, b = group[:len(group)//2*2:2], group[1::2]
                u, v = graph[a, slot].copy(), graph[b, slot].copy()
                valid = (graph[a] != v[:, None]).all(1) & (graph[b] != u[:, None]).all(1)
                graph[a[valid], slot], graph[b[valid], slot] = v[valid], u[valid]
    return graph


def fit(x, y, query):
    mean, scale = x.mean(0), x.std(0).clip(min=1e-4)
    x, query = (x-mean)/scale, (query-mean)/scale
    center = y.mean(0)
    weights = np.linalg.solve(x.T @ x + len(x)*.01*np.eye(x.shape[1]), x.T @ (y-center))
    return query @ weights + center


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", choices=("S1", "S2"), required=True)
    parser.add_argument("--audit-local", action="store_true")
    args = parser.parse_args()
    if args.audit_local and args.round != "S2":
        parser.error("--audit-local requires --round S2")
    with h5py.File(DATA) as source:
        section = column(source["obs/library_key"])
        donor = column(source["obs/donor_id"])
        coords = np.column_stack([column(source["obs/"+key]) for key in ("x", "y")])
        genes = column(source["var/_index"])
        matrix = source["X"]
        raw = csr_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                         shape=tuple(matrix.attrs["shape"])).toarray().astype(float)
    rng = np.random.default_rng(7)
    hidden = np.sort(rng.choice(len(genes), len(genes)//5, replace=False))
    visible = np.setdiff1d(np.arange(len(genes)), hidden)
    depth = raw[:, visible].sum(1)
    expression = np.log1p(1000 * raw / depth.clip(min=1)[:, None])
    names = sorted(set(section))
    refs, centers, true = {}, {}, {}
    for name in names:
        ids = rng.permutation(np.flatnonzero(section == name))
        n = min(4000, len(ids)//2)
        refs[name], centers[name] = ids[:n], ids[n:2*n]
        true[name] = refs[name][cKDTree(coords[refs[name]]).query(coords[centers[name]], k=8)[1]]
    records, graph_audits = [], []
    for heldout in names:
        training = [name for name in names if name != heldout]
        train_refs = np.concatenate([refs[name] for name in training])
        x = expression[:, visible]
        mean, scale = x[train_refs].mean(0), x[train_refs].std(0).clip(min=1e-4)
        km = MiniBatchKMeans(n_clusters=8, n_init=1, random_state=7, batch_size=1024)
        km.fit((x[train_refs]-mean)/scale)
        tags = km.predict((x-mean)/scale)
        graphs = {}
        for name in names:
            graphs[name] = dict(true=true[name], shuffled=true[name][rng.permutation(len(true[name]))],
                                degree=rewire(true[name], rng), composition=rewire(true[name], rng, tags))
            for arm, graph in graphs[name].items():
                composition = np.eye(8)[tags[graph]].sum(1)
                original_composition = np.eye(8)[tags[true[name]]].sum(1)
                distance = np.linalg.norm(coords[graph]-coords[centers[name], None], axis=2)
                degree_difference = int(np.abs(np.bincount(graph.ravel(), minlength=len(raw))
                                               - np.bincount(true[name].ravel(), minlength=len(raw))).max())
                if arm in ("degree", "composition"):
                    assert degree_difference == 0
                if arm == "composition":
                    assert np.array_equal(composition, original_composition)
                graph_audits.append(dict(heldout=heldout, section=name, arm=arm,
                    sender_degree_max_difference=degree_difference,
                    composition_max_difference=int(abs(composition-original_composition).max()),
                    mean_distance=float(distance.mean()), median_distance=float(np.median(distance)),
                    original_edge_fraction=float((graph[:, :, None] == true[name][:, None, :]).any(2).mean())))
        inputs, targets = {}, {}
        for name in names:
            ids = centers[name]
            targets[name] = expression[ids][:, hidden]
            if args.round == "S1":
                local = expression[ids][:, visible]
                # All learned arms have identical widths. Local duplication
                # supplies a matched-width baseline with adjusted effective penalty.
                inputs[name] = {"local": np.column_stack([local, local])}
                for arm, graph in graphs[name].items():
                    neighbor = expression[graph].mean(1)[:, visible]
                    neighbor_hidden = expression[graph].mean(1)[:, hidden]
                    # Neighbor-hidden features require a baseline of equal width.
                    inputs[name][arm] = np.column_stack([local, neighbor, neighbor_hidden])
                inputs[name]["local"] = np.column_stack([local, local, np.zeros((len(ids), len(hidden)))])
            else:
                # S2 removes all target-gene measurements from neighboring inputs.
                local = np.column_stack([expression[ids][:, visible], np.log1p(depth[ids])])
                inputs[name] = {"local": np.column_stack([local, local])}
                for arm, graph in graphs[name].items():
                    neighbor = np.column_stack([expression[graph].mean(1)[:, visible],
                                                np.log1p(depth[graph]).mean(1)])
                    inputs[name][arm] = np.column_stack([local, neighbor])
                composition = np.eye(8)[tags[true[name]]].mean(1)
                neighbor_depth = np.log1p(depth[true[name]]).mean(1, keepdims=True)
                nuisance = np.column_stack([composition, neighbor_depth])
                inputs[name]["composition_depth"] = np.column_stack([local, nuisance])
                if args.audit_local:
                    inputs[name]["local_single"] = local
                    inputs[name]["local_zero_padded"] = np.column_stack([local, np.zeros_like(local)])
            reverse = expression[true[name][:, ::-1]].mean(1)
            assert np.allclose(reverse, expression[true[name]].mean(1), rtol=1e-12, atol=1e-12)
        train_y = np.concatenate([targets[name] for name in training])
        predictions = {"training_mean": np.broadcast_to(train_y.mean(0), targets[heldout].shape),
                       "neighbor_mean": expression[true[heldout]].mean(1)[:, hidden]}
        if args.round == "S2":
            # Explicitly diagnostic extra-information arm, retained for S1 comparison.
            predictions["neighbor_mean"] = expression[true[heldout]].mean(1)[:, hidden]
        for arm in inputs[heldout]:
            train_x = np.concatenate([inputs[name][arm] for name in training])
            predictions[arm] = fit(train_x, train_y, inputs[heldout][arm])
        for arm, prediction in predictions.items():
            error = prediction-targets[heldout]
            records.append(dict(section=heldout, donor=str(donor[centers[heldout][0]]), arm=arm,
                                n=len(error), rmse=float(np.sqrt(np.mean(error**2))),
                                per_gene_rmse=np.sqrt(np.mean(error**2, axis=0)).tolist()))
    result = dict(round=args.round, data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  target_genes=genes[hidden].tolist(), visible_genes=genes[visible].tolist(),
                  cells={name: dict(reference=len(refs[name]), target=len(centers[name])) for name in names},
                  records=records, graph_audits=graph_audits, neighbor_order_invariant=True)
    result["macro"] = {arm: float(np.mean([row["rmse"] for row in records if row["arm"] == arm]))
                       for arm in predictions}
    filename = "S2-local-audit.json" if args.audit_local else args.round + ".json"
    (HERE / filename).write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result["macro"], indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
