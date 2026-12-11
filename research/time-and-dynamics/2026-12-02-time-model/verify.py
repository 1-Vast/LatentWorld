"""Audit the frozen score archive against independent source panels and raw WOT libraries."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent.parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def human_source(name):
    if name == "cuomo":
        path = RESEARCH / "2026-12-01-server-rollout/inputs/cuomo.npz"
    else:
        path = RESEARCH / "2026-12-01-partial-observation/intervals/jerber_means.npz"
    with np.load(path) as panel:
        if name == "cuomo":
            valid = (panel["split"] == "test") & (panel["cells"].min(1) >= 10)
            group = panel["experiment"]
        else:
            valid = (panel["unit"] == "pool1") & (panel["counts"].min(1) >= 10)
            group = panel["donor"]
        valid &= np.isfinite(panel["mean"]).all(axis=(1, 2))
        return path, panel["mean"][valid].astype(float), group[valid]


def compare(scores, predictions, truth, groups, paths):
    assert predictions.shape == truth.shape and np.isfinite(predictions).all()
    errors = np.linalg.norm(predictions - truth, axis=-1) / np.sqrt(truth.shape[-1])
    lags = np.diff(paths, axis=1).ravel()
    distinct = np.unique(lags)
    by_group = {
        str(group): [errors[groups == group][:, lags == h].mean() for h in distinct]
        for group in np.unique(groups)
    }
    horizons = np.array(list(by_group.values())).mean(axis=0)
    actual = [horizons.mean(), *horizons, *(np.mean(v) for v in by_group.values())]
    stored = [scores["macro"], *(scores["horizon"][str(h)] for h in distinct),
              *(scores["group_macro"][g] for g in by_group)]
    return float(np.max(np.abs(np.array(actual) - stored)))


def raw_check(panel, receipt):
    archive = RESEARCH.parent / "datatset/Waddington-OT/GSE115943_RAW.tar"
    assert sha(archive) == receipt["archive_sha256"]
    # Reconstruct one deliberately different date in each of the six condition/library groups.
    rows = []
    for condition in ("Dox", "2i", "serum"):
        for batch in ("C1", "C2"):
            ids = np.flatnonzero((panel["condition"] == condition) & (panel["batch"] == batch))
            ids = ids[np.argsort(panel["days"][ids])]
            rows.append(ids[len(ids) // 2 if batch == "C1" else -1])
    deltas = {}
    with tarfile.open(archive) as source:
        files = {item.name.split("_")[0]: item for item in source if item.name.endswith(".h5")}
        for idx in rows:
            gsm = str(panel["gsm"][idx])
            with h5py.File(io.BytesIO(source.extractfile(files[gsm]).read())) as f:
                group = f["mm10"]
                matrix = csc_matrix((group["data"][:], group["indices"][:], group["indptr"][:]),
                                    shape=tuple(group["shape"][:]))
                total = np.asarray(matrix.sum(axis=0)).ravel().astype(float)
                ok = total >= 500
                by_name = {name: i for i, name in enumerate(group["genes"].asstr()[:])}
                rank = [by_name[name] for name in panel["gene"]]
                values = np.log1p(matrix[rank][:, ok].toarray() * (1e4 / total[ok]))
                assert int(ok.sum()) == panel["n"][idx]
                deltas[gsm] = float(np.abs(values.mean(axis=1) - panel["x"][idx]).max())
    return deltas


def main():
    final = read("test.json")
    dev, original = read("development.json"), read("development_before_retry.json")
    assert dev["rows"] == original["rows"] and dev["incumbent"] == original["incumbent"]
    for filename, digest in dev["code_sha256"].items():
        assert sha(ROOT / filename) == digest
    assert sha(ROOT / "PROTOCOL.md") == dev["protocol_sha256"]
    assert sha(ROOT / "development.json") == final["development_sha256"]
    incumbent, score = dev["rows"][0]["parent"], 1.
    for index, row in enumerate(dev["rows"], 1):
        candidate_score = np.mean([row["raw"][n]["macro"] / denominator for n, denominator in dev["denominators"].items()])
        keep = candidate_score < score * .998
        assert row["round"] == index and row["parent"] == incumbent and abs(score - row["parent_score"]) < 1e-12
        assert abs(candidate_score - row["score"]) < 1e-12 and keep == row["accepted"]
        if keep:
            incumbent, score = row["candidate"], candidate_score
    assert len(dev["rows"]) == 10 and incumbent == dev["incumbent"]
    errors, weak_errors, phase_errors, observations = [], [], [], {}
    references = {}
    for name in ("cuomo", "jerber"):
        path, x, g = human_source(name)
        assert sha(path) == final["input_sha256"][name]
        references[name] = (x, g)
        with np.load(ROOT / f"{name}_pred.npz") as p:
            pairs = p["pairs"]
            y = x[:, pairs[:, 1]]
            np.testing.assert_array_equal(g, p["group"])
            np.testing.assert_array_equal(y, p["truth"])
            for arm, metrics in final[name]["scores"].items():
                errors.append(compare(metrics, p[arm], y, g, pairs))
            observations[name] = [len(x), len(pairs), y.shape[-1]]
    receipt = read("wot_source.json")
    assert sha(ROOT / "wot.npz") == receipt["panel_sha256"] == final["input_sha256"]["wot"]
    with np.load(ROOT / "wot.npz") as panel, np.load(ROOT / "wot_pred.npz") as p:
        assert len(panel["x"]) == receipt["libraries"] and int(sum(panel["n"])) == receipt["cells"]
        raw = raw_check(panel, receipt)
        for tag, results in final["wot"].items():
            condition = tag.split("_")[0]
            rows = np.flatnonzero((panel["condition"] == condition) & (panel["batch"] == "C2"))
            rows = rows[np.argsort(panel["days"][rows])]
            x, g = panel["x"][None, rows], np.array(["C2"])
            pairs = p[tag + "_pairs"]
            y = x[:, pairs[:, 1]]
            np.testing.assert_array_equal(y, p[tag + "_truth"])
            for arm, metrics in results["scores"].items():
                errors.append(compare(metrics, p[tag + "_" + arm], y, g, pairs))
            references[condition] = (x, g)
            observations[tag] = [len(x), len(pairs), y.shape[-1]]
    weak = read("weak_time.json")
    for name, results in weak.items():
        x, g = references[name]
        with np.load(ROOT / f"weak_{name}.npz") as p:
            pairs, days = p["pairs"], p["t"]
            y = x[:, pairs[:, 1]]
            np.testing.assert_array_equal(y, p["truth"])
            for arm, metrics in results["methods"].items():
                weak_errors.append(compare(metrics["forecast"], p[arm], y, g, pairs))
                estimate = p[arm + "_phase"]
                mae = np.mean([abs(estimate[g == group] - days).mean() for group in np.unique(g)])
                phase_errors.append(abs(float(mae) - metrics["time_mae"]))
    for differences in (errors, weak_errors, phase_errors, list(raw.values())):
        assert max(differences) < 1e-12
    result = dict(accepted_rounds=[row["round"] for row in dev["rows"] if row["accepted"]],
                  frozen_retry_same_rows=True, main_score_arrays=len(errors), weak_score_arrays=len(weak_errors),
                  main_max_error=max(errors), weak_max_error=max(weak_errors), weak_time_mae_max_error=max(phase_errors),
                  raw_wot_six_libraries_max_errors=raw, observations_histories_paths_genes=observations)
    (ROOT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
