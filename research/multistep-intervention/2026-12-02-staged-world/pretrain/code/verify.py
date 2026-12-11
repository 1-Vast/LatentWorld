"""Recompute evidence-file scores and check splits, checksums, and frozen RNA identity."""

import argparse
import json

import numpy as np

from acquire import ROOT, digest
from anchor_budget import evaluate as anchor_evaluate
from prepare import RESEARCH, SOURCE_PATHS
from run import ARMS, EXTERNAL, SEEDS, anchor_pool, target_panel


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def rmse(pred, measured):
    return np.sqrt(np.mean((pred - measured)**2, dtype=np.float64))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_predictions(folder, name, rows, expected_genes):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        measured, groups = data["measured"], data["test_groups"]
        n_steps = measured.shape[1]
        assert measured.shape[-1] == len(expected_genes)
        for key, values in rows.items():
            for h in range(n_steps):
                group_rmse = {g: rmse(data[key][groups == g, h], measured[groups == g, h])
                              for g in sorted(set(groups))}
                assert set(group_rmse) == set(values["groups_by_horizon"][h])
                for g in group_rmse:
                    check(group_rmse[g], values["groups_by_horizon"][h][g])
                check(np.mean(list(group_rmse.values())), values["macro_by_horizon"][h])


def verify(name, folder):
    result = load(folder / f"{name}.json")
    panel = ROOT / "data" / f"{name}.npz"
    assert digest(panel, "sha256") == result["panel_sha256"]
    with np.load(panel, allow_pickle=False) as data:
        split, group, barcode, gene = (data[k] for k in ("split", "group", "barcode", "gene"))
        modality_dim = data["a"].shape[1]
        assert len(barcode) == len(set(barcode))
        assert np.all(np.isfinite(data["x"])) and np.all(np.isfinite(data["a"]))
        if name in {"sctie", "dynavelo_motif", "bmmc"}:
            for one, two in [("train", "dev"), ("train", "test"), ("dev", "test")]:
                assert not set(group[split == one]) & set(group[split == two])
        if name == "sctie":
            assert set(group[split == "test"]) == {"6-1", "6-2"}
            assert set(group[split == "train"]) == {"2-1", "2-2", "4-1"}
        anchors, perm = anchor_pool(group[split == "train"])
        assert np.all(anchors != perm) and set(anchors) == set(perm)
        assert len(anchors) == result["n_anchors10"]
    assert result["epochs"] == 48 and result["seeds"] == list(SEEDS)
    assert list(result["arms"]) == [arm[0] for arm in ARMS]
    assert result["independent_rna_identical"]
    for seed_index, _ in enumerate(SEEDS):
        p2, p4 = (result["arms"][k]["per_seed"][seed_index] for k in ("P02", "P04"))
        assert p2["rna_weight_sha256"] == p4["rna_weight_sha256"]
    for file, sha in result["outputs"].items():
        assert digest(folder / file, "sha256") == sha
    with np.load(folder / f"{name}-snapshot-errors.npz", allow_pickle=False) as data:
        test = data["group"]
        assert np.array_equal(test, group[split == "test"])
        for key, val in result["snapshots"].items():
            for g, score in val["test"].items():
                check(float(np.sqrt(data[key][test == g].mean())), score)
        for key, val in result["arms"].items():
            for g, score in val.get("test_cross_rmse", {}).items():
                check(float(np.sqrt(data[key][test == g].mean())), score)
    if name == "sctie":
        with np.load(folder / "sctie-day6.npz", allow_pickle=False) as data:
            for key, rows in result["day6"].items():
                for i, score in enumerate(rows.values()):
                    check(rmse(data[key], data["measured"][i]), score)
    if name == "dynavelo_motif":
        ranges = load(folder / "motif-ranges.json")
        assert ranges["sha256"] == result["panel_sha256"]
        assert ranges["n_genes"] == len(gene) and ranges["n_motif"] == modality_dim
        for item in ranges["sample_receipts"].values():
            assert all(len(a["sha256_by_range"]) > 0 for a in item["assets"])
            for entry in item["assets"]:
                spans = [tuple(map(int, key.split("-"))) for key in entry["sha256_by_range"]]
                assert all(0 <= first <= last < entry["source_bytes"] for first, last in spans)
                assert sum(b-a+1 for a, b in spans) <= entry["ranged_bytes"] < entry["source_bytes"]
    if name == "pbmc_transfer":
        for ds, rows in result["source_modalities_future"].items():
            verify_predictions(folder, f"{name}-{ds}", rows, gene)
            _, train, test, group = target_panel(EXTERNAL[ds], gene, ds)
            metadata = result["external_panels"][ds]
            assert train.sum() == metadata["n_train"] and test.sum() == metadata["n_test"]
            assert sorted(set(group[test])) == metadata["test_groups"]
            assert digest(EXTERNAL[ds], "sha256") == metadata["sha256"]
        calibrated = load(folder / "aligned-shift.json")
        for ds, rows in calibrated["datasets"].items():
            verify_predictions(folder, f"aligned-shift-{ds}", rows, gene)
        assert calibrated["source_weights_sha256"] == result["outputs"]["pbmc_transfer-frozen-rna.npz"]
        for file, sha in calibrated["outputs"].items():
            assert digest(folder / file, "sha256") == sha
    return {"arms": len(result["arms"]), "three_seed_runs": len(result["arms"])*len(SEEDS),
            "n_train": int(sum(split == "train")), "n_dev": int(sum(split == "dev")),
            "n_test": int(sum(split == "test")), "rna_features": len(gene), "second_modality_features": modality_dim,
            "test_rmse_and_hashes_recomputed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-receipt", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "evidence"
    names = ("sctie", "pbmc", "bmmc", "pbmc_transfer", "dynavelo_motif")
    result = {name: verify(name, folder) for name in names}
    for name, values in load(folder / "anchor-budget.json").items():
        replayed = anchor_evaluate(name)
        for control, val in values.items():
            assert replayed[control]["alpha"] == val["alpha"]
            check(replayed[control]["macro_rmse"], val["macro_rmse"])
    result["anchor_only_ridge_recomputed"] = True
    checked = []
    for row in load(folder / "sources.json"):
        source = ROOT / "data" / row["file"]
        if "sha256" in row and source.exists():
            assert digest(source, "sha256") == row["sha256"]
            checked.append(row["file"])
    result["local_raw_files_verified"] = checked
    bmmc = load(folder / "panels.json")["bmmc"]
    assert digest(RESEARCH / SOURCE_PATHS["bmmc"], "sha256") == bmmc["source_sha256"]
    if args.write_receipt:
        (folder / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
