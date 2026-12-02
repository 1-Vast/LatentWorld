"""Replay production weights, split identities and per-drug errors from the published panel."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from src.world.data import Archive
from src.world.training import endpoint_partitions, load_experiment
from src.world.trajectory import predict_rollout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_raw(path):
    """Independently recover every sampled cell, including its well and full-library normalization."""
    import h5py
    from scipy.sparse import csr_matrix

    wells = np.load(HERE / "wells.npz")
    indices = np.load(HERE / "raw-indices.npz")
    selected = np.unique(np.concatenate([indices["sources"].ravel(), indices["targets"].ravel()]))
    expected_hash = "603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a"
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    fingerprint = hasher.hexdigest()
    assert fingerprint == expected_hash
    with h5py.File(path) as f:

        def categories(key):
            g = f[key]
            return g["categories"].asstr()[:][g["codes"][:]]

        gene = categories("var/ensembl_id")
        cols = [np.flatnonzero(gene == k).item() for k in wells["feature_names"]]
        meta = [
            categories("obs/" + k)[selected]
            for k in ("cell_line", "replicate", "plate", "perturbation", "well")
        ]
        clock, dose = (f["obs/" + k][:][selected] for k in ("time", "dose_value"))
        pos = f["X/indptr"][:]
        counts, col_ids = f["X/data"], f["X/indices"]
        sampled = np.zeros((len(selected), len(cols)), dtype=float)
        for first in np.unique(selected // 1024) * 1024:
            last = min(first + 1024, len(pos) - 1)
            i, j = np.searchsorted(selected, [first, last])
            start, end = pos[[first, last]]
            x = csr_matrix(
                (counts[start:end], col_ids[start:end], pos[first : last + 1] - start),
                shape=(last - first, len(gene)),
            )[selected[i:j] - first]
            sampled[i:j] = np.log1p(x[:, cols].toarray().astype(float) * 10000 / np.asarray(x.sum(1)))
    worst = 0.0
    for role, raw_key in (("source", "sources"), ("target", "targets")):
        for i, ids in enumerate(indices[raw_key]):
            loc = np.searchsorted(selected, ids)
            fields = wells["target_id"][i].split("/")[1:]
            for k, value in enumerate(fields[:3]):
                assert np.all(meta[k][loc] == value)
            assert np.all(clock[loc] == float(fields[3]))
            assert np.all(meta[3][loc] == (fields[4] if role == "target" else "control"))
            assert np.all(dose[loc] == (float(fields[5]) if role == "target" else 0))
            if role == "target":
                assert np.all(meta[4][loc] == fields[6])
            worst = max(worst, np.max(np.abs(sampled[loc] - wells[role + "_x"][i])).item())
    assert worst < 1e-6
    print(json.dumps(dict(raw_file_sha256=fingerprint, sampled_cells=len(selected), raw_max_diff=worst)))


def source_query(archive, rows, starting_rows, path):
    """An allowlist prevents expression from a later harvest entering the query."""
    d = archive.data
    meta = (
        "feature_names",
        "expression_unit",
        "observation_unit",
        "species",
        "normalization_target_sum",
        "source_kind",
        "endpoint_label",
        "dose_unit",
        "action_version",
        "action_fp_names",
    )
    first = ("source_x", "source_valid", "source_observed", "source_id", "background_id")
    scheduled = ("active", "intensity", "action_fp_x", "action_fp_mask", "event", "elapsed_hours")
    if "trajectory_id" in d:
        scheduled += ("trajectory_id", "step_index")
    fields = {k: d[k] for k in meta}
    fields.update({k: d[k][starting_rows] for k in first})
    fields.update({k: d[k][rows] for k in scheduled})
    np.savez_compressed(path, **fields)


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    report = json.loads((HERE / "scores.json").read_text())
    parent = HERE.parent / "production/artifacts/base.pt"
    for k, h in report["inputs"].items():
        assert sha(parent if k == "base.pt" else HERE / k) == h
    for name, fingerprint in report["checkpoints"].items():
        assert sha(HERE / name) == fingerprint
    assert len(report["checkpoints"]) == 12
    wells = Archive(HERE / "wells.npz", "endpoint")
    chains = Archive(HERE / "chains.npz", "endpoint")
    assert wells.provenance_audit["status"] == chains.provenance_audit["status"] == "passed"
    d = wells.data
    physical = np.load(HERE / "raw-indices.npz")
    ids = [
        set(np.concatenate([physical[k][wells.indices(s)].ravel() for k in ("sources", "targets")]))
        for s in ("train", "val", "test")
    ]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    pairs = np.load(HERE / "chain-index.npz")["pairs"]
    l, r = pairs.T
    np.testing.assert_array_equal(d["condition_id"][l], d["condition_id"][r])
    np.testing.assert_array_equal(d["intensity"][l], d["intensity"][r])
    np.testing.assert_array_equal(d["split"][l], d["split"][r])
    np.testing.assert_array_equal(chains.data["source_x"][1::2], d["target_x"][l])
    np.testing.assert_array_equal(chains.data["target_x"][1::2], d["target_x"][r])
    np.testing.assert_array_equal(chains.data["source_sample_id"][1::2], d["target_sample_id"][l])
    np.testing.assert_equal(d["elapsed_hours"][l], 24)
    np.testing.assert_equal(d["elapsed_hours"][r], 72)
    np.testing.assert_equal(chains.data["event"][1::2], 2)
    np.testing.assert_equal(chains.data["elapsed_hours"][1::2], 48)

    pred = np.load(HERE / "predictions.npz")
    test = wells.indices("test")
    ct = chains.indices("test")
    np.testing.assert_array_equal(pred["A_well_rows"], test)
    np.testing.assert_array_equal(pred["B_well_rows"], pairs[d["split"][l] == "test"])
    np.testing.assert_array_equal(pred["A_target"], d["target_x"][test].mean(1))
    np.testing.assert_array_equal(pred["B_target"], chains.data["target_x"][ct[1::2]].mean(1))
    max_error = 0.0
    scores_checked = 0
    for stage, models in report["by_drug"].items():
        target, keys = pred[f"{stage}_target"], pred[f"{stage}_keys"]
        for tag, reported in models.items():
            delta = pred[f"{stage}_{tag}"].astype(float) - target
            well_error = np.linalg.norm(delta, axis=1) / np.sqrt(target.shape[1])
            by_drug = {k: well_error[keys == k].mean() for k in np.unique(keys)}
            assert set(by_drug) == set(reported["by_drug"])
            errors = [abs(v - reported["by_drug"][k]) for k, v in by_drug.items()]
            errors.append(abs(np.mean(list(by_drug.values())) - reported["macro"]))
            max_error = max(max_error, *errors)
            scores_checked += 1
    assert max_error < 1e-7

    weights = torch.load(parent, weights_only=True, map_location="cpu")
    part = endpoint_partitions(wells)
    calibrated = endpoint_partitions(chains)
    max_a = max_b = 0.0
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        aq, bq = temp / "single.npz", temp / "schedule.npz"
        source_query(wells, test, test, aq)
        qa = Archive(aq, "query")
        source_query(chains, ct, np.repeat(ct[::2], 2), bq)
        for seed in (19, 43):
            for arm in ("inherit", "reset", "freeze"):
                ap, bp = (HERE / f"{k}-{seed}-{arm}.pt" for k in ("a", "b"))
                model, a, stats = load_experiment(ap, "cpu")
                b = torch.load(bp, weights_only=True, map_location="cpu")
                assert a["base_transfer"] == arm and a["parent_hash"] == sha(parent)
                assert b["parent_hash"] == sha(ap) and b["trajectory_horizon"] == 2
                assert a["archive_hash"] == sha(HERE / "wells.npz") and b["archive_hash"] == sha(
                    HERE / "chains.npz"
                )
                assert a["endpoint_partitions"] == part and not b["legacy_unassigned_partitions"]
                for role, keys in b["endpoint_partitions"].items():
                    for k, members in keys.items():
                        assert set(members) == set(part[role][k]) | set(calibrated[role][k])
                if arm == "freeze":
                    for k in weights["base_initial_state"]:
                        v = a["world_state"]["transition." + k]
                        w = weights["world_state"]["transition." + k]
                        if k == "protocol_weights":
                            v, w = v[:2], w[:2]
                        assert torch.equal(v, w)
                estimates = []
                for start in range(0, len(test), 24):
                    rows = np.arange(start, min(start + 24, len(test)))
                    batch = qa.batch(rows, stats, "cpu")
                    noise = torch.randn(
                        len(rows),
                        32,
                        model.world.config.latent,
                        generator=torch.Generator().manual_seed(300 + start),
                    )
                    result = model(batch["source"], batch["condition"], n=32, steps=3, noise=noise)
                    estimates.append(stats.inverse(result["expression"]).mean(1).numpy())
                recorded = pred[f"A_{arm}_{seed}_native_generated"]
                max_a = max(max_a, abs(np.concatenate(estimates) - recorded).max().item())
                for variant, path in (("A", ap), ("B", bp)):
                    output = temp / "open.npz"
                    predict_rollout(path, bq, output)
                    with np.load(output) as result:
                        second = result["expression_mean"][1::2]
                    delta = abs(second - pred[f"B_{variant}_{arm}_{seed}_open"]).max().item()
                    max_b = max(max_b, delta)
    assert max_a < 1e-5 and max_b < 1e-5
    print(
        json.dumps(
            dict(
                checkpoints=12,
                scores=scores_checked,
                independent_rmse_error=max_error,
                single_generation_max_diff=max_a,
                open_schedule_max_diff=max_b,
                disjoint_raw_cell_counts=[len(k) for k in ids],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw", type=Path, help="original sci-Plex3 H5AD for the optional raw-cell audit"
    )
    args = parser.parse_args()
    verify()
    if args.raw:
        verify_raw(args.raw)
