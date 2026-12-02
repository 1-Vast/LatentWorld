"""Match BMMC protein PCA fits on the existing 10% RNA–ADT anchors."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATE = HERE.parent
sys.path.insert(0, str(STATE))
from run import pca, ridge


def axes(adt, center):
    residual = adt - center
    _, vectors = np.linalg.eigh(residual.T @ residual)
    return vectors[:, -32:]


def project(prediction, center, basis):
    return (prediction - center) @ basis @ basis.T + center


def fold(panel, site, reference):
    sites, donors, rows = panel["site"], panel["donor"], panel["rows"]
    test = np.flatnonzero(sites == site)
    train = np.flatnonzero((sites != site) & ~np.isin(donors, donors[test]))
    groups = np.char.add(np.char.add(sites, "/"), donors)
    rng = np.random.default_rng(431)
    blocks = [rng.permutation(train[groups[train] == g]) for g in np.unique(groups[train])]
    anchors = np.concatenate([block[:len(block) // 10] for block in blocks])
    assert (len(train), len(anchors), len(test)) == (2400, 240, 1200)
    assert not np.intersect1d(donors[train], donors[test]).size
    np.testing.assert_array_equal(rows[test], reference[f"{site}_rows"])
    np.testing.assert_array_equal(donors[test], reference[f"{site}_donor"])

    rna, adt = panel["rna"], panel["adt"].astype(float)
    genes = np.argsort(rna[train].var(0), kind="stable")[-384:]
    z = pca(rna[:, genes].astype(float), train, 32)
    direct = ridge(z[anchors], adt[anchors])(z[test])
    anchor_center = adt[anchors].mean(0)
    all_center = adt[train].mean(0)
    anchor_axes = axes(adt[anchors], anchor_center)
    all_axes = axes(adt[train], all_center)
    fixed_center_axes = axes(adt[train], anchor_center)
    predictions = {
        "H7": direct,
        "anchor_pca": project(direct, anchor_center, anchor_axes),
        "H8": project(direct, all_center, all_axes),
        "all_axes_anchor_decode": project(direct, anchor_center, all_axes),
        "all_fixed_anchor_center": project(direct, anchor_center, fixed_center_axes),
    }
    errors = {name: np.mean((pred - adt[test]) ** 2, axis=1) for name, pred in predictions.items()}
    replay = {}
    for name in ("H7", "H8"):
        baseline = reference[f"{site}_{name}"]
        np.testing.assert_allclose(errors[name], baseline, atol=1e-9, rtol=0)
        replay[name] = float(np.max(np.abs(errors[name] - baseline)))
    scores = {name: {d: float(np.sqrt(loss[donors[test] == d].mean()))
                    for d in np.unique(donors[test])} for name, loss in errors.items()}
    archive = dict(errors, train_rows=rows[train], anchor_rows=rows[anchors],
                   rows=rows[test], donor=donors[test])
    return scores, archive, replay


def main():
    panel_path = STATE / "bmmc.npz"
    panel_hash = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    original = json.loads((STATE / "results.json").read_text(encoding="utf-8"))
    assert panel_hash == original["panel_sha256"]
    with np.load(panel_path, allow_pickle=False) as archive:
        panel = dict(archive)
    by_donor, records, replay = {}, {}, {}
    with np.load(STATE / "cell_errors.npz", allow_pickle=False) as reference:
        for site in np.unique(panel["site"]):
            by_donor[site], values, replay[site] = fold(panel, site, reference)
            records.update({f"{site}_{key}": value for key, value in values.items()})

    by_site = {site: {name: float(np.mean(list(donors.values()))) for name, donors in scores.items()}
               for site, scores in by_donor.items()}
    macro = {name: float(np.mean([scores[name] for scores in by_site.values()]))
             for name in next(iter(by_site.values()))}
    for name in ("H7", "H8"):
        np.testing.assert_allclose(macro[name], original["macro_rmse"][name], atol=1e-9, rtol=0)
    comparisons = {
        "H7_to_anchor_pca": ("H7", "anchor_pca"),
        "anchor_pca_to_H8": ("anchor_pca", "H8"),
        "anchor_pca_to_all_axes_anchor_decode": ("anchor_pca", "all_axes_anchor_decode"),
        "all_axes_anchor_decode_to_H8": ("all_axes_anchor_decode", "H8"),
        "anchor_pca_to_all_fixed_anchor_center": ("anchor_pca", "all_fixed_anchor_center"),
    }
    differences = {key: {site: scores[left] - scores[right] for site, scores in
                         {**by_site, "macro": macro}.items()} for key, (left, right) in comparisons.items()}
    result = dict(panel_sha256=panel_hash, macro_rmse=macro, rmse_by_site=by_site,
                  rmse_by_site_donor=by_donor, rmse_reduction=differences,
                  max_abs_replay_difference_cell_mse=replay)
    np.savez_compressed(HERE / "cell_errors.npz", **records)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print(json.dumps(macro))


if __name__ == "__main__":
    main()
