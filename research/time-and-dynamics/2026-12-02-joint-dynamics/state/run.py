"""Compare RNA representations on same-cell ADT with donor-disjoint site folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def ridge(x, y, w=None):
    w = np.full(len(x), 1 / len(x)) if w is None else w / w.sum()
    mx, my = w @ x, w @ y
    left = ((x - mx) * w[:, None]).T
    slope = np.linalg.solve(left @ (x - mx) + .01 * np.eye(x.shape[1]), left @ (y - my))
    return lambda query: (query - mx) @ slope + my


def pca(x, fit, rank):
    center = x[fit].mean(0)
    centered = x[fit] - center
    _, basis = np.linalg.eigh(centered.T @ centered)
    return (x - center) @ basis[:, -rank:]


def fold(data, site):
    donor, sites = data["donor"], data["site"]
    test = np.flatnonzero(sites == site)
    train = np.flatnonzero((sites != site) & ~np.isin(donor, donor[test]))
    assert not (set(donor[train]) & set(donor[test]))
    group = np.char.add(np.char.add(sites, "/"), donor)
    rng = np.random.default_rng(431)
    blocks = [rng.permutation(train[group[train] == g]) for g in np.unique(group[train])]
    anchors10 = np.concatenate([b[:len(b)//10] for b in blocks])
    anchors25 = np.concatenate([b[:len(b)//4] for b in blocks])
    shuffled = np.concatenate([np.roll(b, 1) for b in blocks])
    order = np.concatenate(blocks)
    y = data["adt"].astype(float)

    def features(ids):
        columns = np.argsort(data["rna"][ids].var(0), kind="stable")[-384:]
        return data["rna"][:, columns].astype(float)

    x = features(train)
    z = pca(x, train, 32)
    z8 = z[:, -8:]
    direct = ridge(x[train], y[train])
    target_space = pca(direct(x), train, 32)
    group_x = np.stack([z[b].mean(0) for b in blocks])
    group_y = np.stack([y[b].mean(0) for b in blocks])

    def marginal_constraints(anchors):
        weights = np.r_[np.full(len(anchors), .5 / len(anchors)),
                        np.full(len(blocks), .5 / len(blocks))]
        readout = ridge(np.vstack([z[anchors], group_x]), np.vstack([y[anchors], group_y]), weights)
        return readout(z[test])

    # Project the unconstrained direct fit onto its training output PCs.
    fitted = direct(x[train])
    y_center = fitted.mean(0)
    decode = np.linalg.lstsq(target_space[train], fitted - y_center, rcond=None)[0]
    z_small = pca(features(anchors10), anchors10, 32)
    y_state = pca(y, train, 32)
    y_basis = np.linalg.lstsq(y_state[train], y[train] - y[train].mean(0), rcond=None)[0]
    pred = dict(
        constant=np.broadcast_to(y[train].mean(0), y[test].shape),
        direct=direct(x[test]),
        H1=ridge(z8[train], y[train])(z8[test]),
        H2=ridge(z[train], y[train])(z[test]),
        H3=target_space[test] @ decode + y_center,
        H4=ridge(z[order], y[shuffled])(z[test]),
        H5=ridge(group_x, group_y)(z[test]),
        H6=ridge(z_small[anchors10], y[anchors10])(z_small[test]),
        H7=ridge(z[anchors10], y[anchors10])(z[test]),
        H8=ridge(z[anchors10], y_state[anchors10])(z[test]) @ y_basis + y[train].mean(0),
        H9=marginal_constraints(anchors10), H10=marginal_constraints(anchors25))
    # Keep per-cell sums of squared error, sufficient to re-aggregate site and donor metrics.
    squared = {label: np.mean((value - y[test]) ** 2, axis=1) for label, value in pred.items()}
    scores = {label: {d: float(np.sqrt(loss[donor[test] == d].mean()))
                       for d in np.unique(donor[test])} for label, loss in squared.items()}
    meta = dict(train_donors=np.unique(donor[train]).tolist(), test_donors=np.unique(donor[test]).tolist(),
                n_train=len(train), n_test=len(test), anchors10=len(anchors10), anchors25=len(anchors25))
    return scores, meta, {**squared, "rows": data["rows"][test], "donor": donor[test]}


def main(panel, out):
    with np.load(panel, allow_pickle=False) as data:
        scores, meta, rows = {}, {}, {}
        for site in np.unique(data["site"]):
            scores[site], meta[site], values = fold(data, site)
            rows.update({f"{site}_{k}": v for k, v in values.items()})
    mean = {k: float(np.mean([np.mean(list(score[k].values())) for score in scores.values()]))
            for k in next(iter(scores.values()))}
    np.savez_compressed(out / "cell_errors.npz", **rows)
    with panel.open("rb") as stream:
        fingerprint = hashlib.sha256(stream.read()).hexdigest()
    (out / "results.json").write_text(json.dumps(dict(panel_sha256=fingerprint, macro_rmse=mean,
                by_site_donor=scores, folds=meta), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(mean))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.panel, a.out)
