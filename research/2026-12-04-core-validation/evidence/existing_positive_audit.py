"""Audit archived prediction and endpoint arrays. This script performs no model selection."""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


ARCHIVE = Path("/root/autodl-tmp")
RELIABILITY = ARCHIVE / "lcw_reliability10_20261203"
sys.path.insert(0, str(RELIABILITY))
from forecast import forecast


def frozen_adipose():
    records = {}
    panel = np.load(RELIABILITY / "source/adipose.npz", allow_pickle=False)
    np.testing.assert_array_equal(panel["ids"], panel["groups"])
    np.testing.assert_array_equal(panel["times"], [0, 24, 48])
    for group in ("runs", "runs-hash"):
        folds = {}
        feature_sets = []
        for path in sorted((RELIABILITY / group / "adipose").glob("*/freeze.json")):
            fold = path.parent
            lock = json.loads(path.read_text())
            train, dev, test = [lock["roles"][key] for key in ("train", "dev", "test")]
            assert list(map(len, (train, dev, test))) == [2, 1, 1]
            assert len(set(train + dev + test)) == 4
            x = panel["x"][np.isin(panel["ids"], train)]
            means = x.mean(axis=(0, 1))
            eligible = np.flatnonzero((means >= np.median(means)) & (x.var((0, 1)) > 1e-10))
            if group == "runs":
                temporal_variance = x.mean(axis=0).var(axis=0)
                indices = eligible[np.argsort(-temporal_variance[eligible], kind="stable")[:64]]
            else:
                indices = sorted(eligible, key=lambda i: hashlib.sha256(str(panel["genes"][i]).encode()).digest())[:64]
            genes = panel["genes"][indices]
            np.testing.assert_array_equal(genes, lock["features"])
            feature_sets.append(set(genes.tolist()))
            arrays = np.load(fold / "results.npz", allow_pickle=False)
            np.testing.assert_array_equal(arrays["groups"], test)
            selected = panel["x"][np.isin(panel["ids"], test)][:, :, indices].astype(float)
            norm = (selected - selected.mean(axis=-1, keepdims=True)) / selected.std(axis=-1, keepdims=True)
            for k, t in (("x0", 0), ("middle", 1), ("y", 2)):
                np.testing.assert_allclose(norm[:, t], arrays[k], atol=1e-12, rtol=0)
            base = np.load(fold / "base.npz", allow_pickle=False)
            weights = dict(base)
            config = json.loads(str(base["config"]))
            weights.update(tail=config["tail"], radius=config["radius"])
            for head in ("open", "direct"):
                checkpoint = np.load(fold / (head + ".npz"), allow_pickle=False)
                weights.update({head + "_" + k: checkpoint[k] for k in checkpoint.files})
            repaint = {}
            for arm in ("open", "direct", "same_direct"):
                replay = forecast(weights, norm[:, 0], genes, arm)
                discrepancy = float(np.max(np.abs(replay["prediction"][:, -1] - arrays[arm])))
                assert discrepancy < 1e-10
                repaint[arm] = discrepancy
            metrics = {k: float(np.sqrt(np.mean((arrays[k] - norm[:, 2])**2))) for k in
                       ("open", "sham", "same_direct", "direct", "ridge", "weighted_ridge", "plain",
                        "reference", "persistence", "no_bias", "restart")}
            folds[test[0]] = dict(train=train, dev=dev, test=test, scores=metrics, replay_max_abs=repaint)
        scores = [row["scores"] for row in folds.values()]
        records[group] = dict(folds=folds, mean={k: float(np.mean([r[k] for r in scores])) for k in scores[0]},
                              wins={k: sum(r["open"] < r[k] for r in scores) for k in scores[0]},
                              common_genes=len(set.intersection(*feature_sets)),
                              pairwise_gene_overlap=[len(a & b) for a, b in combinations(feature_sets, 2)])
    return records


def external_muscle():
    external = ARCHIVE / "lcw_v5_report10_20261203/external"
    sys.path.insert(0, str(external))
    from external import mean_profile
    scores = {}
    for study in ("GSE108503", "GSE309939"):
        prediction = external / (study + "_prediction.npz")
        assert hashlib.sha256(prediction.read_bytes()).hexdigest() == prediction.with_suffix(".sha256").read_text().strip()
        p = np.load(prediction, allow_pickle=False)
        y = np.load(external / (study + "_end.npz"), allow_pickle=False)
        target = mean_profile(y, p["genes"], p["background"])
        values = {k: float(np.sqrt(np.mean((p[k] - target)**2))) for k in ("open", "skip", "direct", "ridge")}
        report = json.loads((external / (study + "_result.json")).read_text())["rmse"]
        assert max(abs(report[k] - v) for k, v in values.items()) < 1e-12
        scores[study] = values
    return scores


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.write_text(json.dumps({"adipose": frozen_adipose(), "muscle": external_muscle()}, indent=2) + "\n")
