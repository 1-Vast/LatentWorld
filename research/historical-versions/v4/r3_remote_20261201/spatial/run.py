"""Held-section prediction when target genes are unavailable anywhere in the section."""
import argparse
import csv
import hashlib
import json
import platform
import socket
from pathlib import Path

import h5py
import numpy as np
import scipy
from scipy.linalg import solve
from scipy.sparse import csr_matrix


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def column(field):
    if isinstance(field, h5py.Dataset):
        return field.asstr()[:] if h5py.check_string_dtype(field.dtype) else field[:]
    codes = field["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Missing entries in {field.name}")
    return column(field["categories"])[codes]


def read_data(path):
    with h5py.File(path) as f:
        matrix = f["X"]
        raw = csr_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                         shape=tuple(matrix.attrs["shape"])).toarray()
        genes = column(f["var/_index"])
        obs = f["obs"]
        sections = column(obs["library_key"])
        coords = np.column_stack((column(obs["x"]), column(obs["y"])))
        donors = column(obs["donor_id"])
    if len(set(genes)) != len(genes) or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Expected unique genes and finite nonnegative expression")
    return raw, genes, sections, coords, donors


def normalize_visible(raw, keep):
    visible = raw[:, keep].astype(np.float64)
    depth = visible.sum(1, keepdims=True).clip(min=1)
    return np.log1p(1000 * visible / depth), depth


def design(visible, centers, neighbors=None, moments=False):
    center = visible[centers]
    if neighbors is None:
        return center
    local = np.zeros_like(center)
    for senders in neighbors.T:
        local += visible[senders]
    local /= neighbors.shape[1]
    if moments:
        return np.column_stack((center, local, center * local))
    return np.column_stack((center, local))


def ridge(features, targets, train_end, penalties):
    train = features[:train_end]
    mean = train.mean(0)
    scale = train.std(0).clip(min=1e-6)
    x = (train - mean) / scale
    y = targets[:train_end]
    y_mean = y.mean(0)
    gram = x.T @ x / len(x)
    rhs = x.T @ (y - y_mean) / len(x)
    test = (features[train_end:] - mean) / scale
    for penalty in penalties:
        fit = solve(gram + penalty * np.eye(len(gram)), rhs, assume_a="pos")
        yield penalty, test @ fit + y_mean


def evaluate(raw, genes, sections, coords, donors, manifest, graph_root):
    penalties = (0.01, 0.001, 0.1)
    names = manifest["section_order"]
    records, audits = [], []
    for mask in manifest["mask_manifest"]:
        graph_file = graph_root / mask["graph_file"]
        if digest(graph_file) != mask["graph_sha256"]:
            raise ValueError("Graph archive hash differs from frozen receipt")
        hidden = np.flatnonzero(np.isin(genes, mask["hidden_genes"]))
        if genes[hidden].tolist() != mask["hidden_genes"]:
            raise ValueError("Hidden panel disagrees with frozen receipt")
        keep = np.flatnonzero(~np.isin(genes, mask["hidden_genes"]))
        visible, depth = normalize_visible(raw, keep)
        labels = np.log1p(1000 * raw[:, hidden].astype(np.float64) / depth)
        with np.load(graph_file, allow_pickle=False) as graph:
            for fold, heldout in enumerate(names):
                order = [i for i in range(len(names)) if i != fold] + [fold]
                receivers = [graph[f"s{i}_center"] for i in order]
                centers = np.concatenate(receivers)
                n_test = len(receivers[-1])
                n_train = len(centers) - n_test
                original, permuted = [], []
                proxy = graph[f"f{fold}_reference_labels"]
                for i, center in zip(order, receivers):
                    refs = graph[f"s{i}_ref"]
                    near = graph[f"s{i}_actual"]
                    rewire = graph[f"f{fold}_s{i}_composition_matched"]
                    if (not (sections[center] == names[i]).all()
                            or not (sections[refs] == names[i]).all()
                            or np.intersect1d(center, refs).size):
                        raise ValueError("Invalid within-section node partition")
                    for edges in (near, rewire):
                        if (edges.shape != (len(center), 8) or not np.isin(edges, refs).all()
                                or not (np.diff(np.sort(edges, axis=1), axis=1) > 0).all()):
                            raise ValueError("Expected eight distinct reference senders per receiver")
                    if (not np.array_equal(np.sort(near.ravel()), np.sort(rewire.ravel()))
                            or (proxy[near] < 0).any()
                            or not np.array_equal(np.sort(proxy[near], axis=1),
                                                  np.sort(proxy[rewire], axis=1))):
                        raise ValueError("Rewire changed degree or receiver proxy composition")
                    original.append(near)
                    permuted.append(rewire)
                changed = raw.copy()
                held_cells = np.flatnonzero(sections == heldout)
                changed[np.ix_(held_cells, hidden)] = 777
                altered, _ = normalize_visible(changed, keep)
                if not np.array_equal(visible, altered):
                    raise ValueError("Held section target channels altered model inputs")
                del changed, altered
                for arm, edges, moments in (
                    ("center", None, False),
                    ("near_mean", original, False),
                    ("rewired_mean", permuted, False),
                    ("near_cross", original, True),
                    ("rewired_cross", permuted, True),
                ):
                    features = design(visible, centers, None if edges is None else np.concatenate(edges),
                                      moments)
                    for penalty, prediction in ridge(features, labels[centers], n_train, penalties):
                        rmse = np.sqrt(np.mean((prediction - labels[centers[n_train:]]) ** 2))
                        records.append(dict(seed=mask["seed"], section=heldout, arm=arm,
                                            penalty=penalty, rmse=float(rmse),
                                            n_train=n_train, n_test=n_test))
                near, rewire = original[-1], permuted[-1]
                audits.append(dict(seed=mask["seed"], section=heldout,
                                   donor=str(donors[held_cells[0]]),
                                   hidden_features=len(hidden), visible_features=len(keep),
                                   held_target_replacement_preserved_features=True,
                                   matched_sender_degree_and_receiver_proxy=True,
                                   retained_edge_fraction=float(
                                       (near[:, :, None] == rewire[:, None, :]).any(2).mean()),
                                   near_median_length=float(np.median(
                                       np.linalg.norm(coords[near] - coords[receivers[-1], None], axis=2))),
                                   rewire_median_length=float(np.median(
                                       np.linalg.norm(coords[rewire] - coords[receivers[-1], None], axis=2)))))
                print(f"seed={mask['seed']} held_section={heldout} scored", flush=True)
    return records, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    data_hash = digest(args.data)
    if data_hash != manifest["data_sha256"]:
        raise ValueError("H5AD hash differs from the frozen receipt")
    raw, genes, sections, coords, donors = read_data(args.data)
    records, audits = evaluate(raw, genes, sections, coords, donors, manifest, args.manifest.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = dict(host=socket.gethostname(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, h5py=h5py.__version__, data_sha256=data_hash,
                  manifest_sha256=digest(args.manifest), scores_sha256=digest(args.out / "scores.csv"),
                  script_sha256=digest(Path(__file__)), primary_penalty=0.01, records=records, audits=audits)
    (args.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
