"""Independent primary score reconstruction and a paired, jointly held out donor swap."""
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def review(root, historical):
    spec = importlib.util.spec_from_file_location("participant", root / "experiment.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    main = root / "initial"
    with np.load(main / "pred.npz") as predicted, np.load(historical) as old:
        genelist = old["genes"].tolist()
        donorlist = old["donors"].tolist()
        indices = [genelist.index(g) for g in predicted["genes"]]
        donors = [donorlist.index(d) for d in predicted["donors"]]
        source = old["truth"][donors][:, :, indices]
    truth = source[:, 1:]
    report = {"per_donor_items": 0, "archive_difference": 0., "max_score_difference": 0.}
    for sub, file, scorefile in (("initial", main/"pred.npz", main/"result.json"),
                                  ("conditional", root/"conditional-pred.npz", root/"conditional.json")):
        archive = json.loads(scorefile.read_text())["scores"]
        table = {}
        with np.load(file) as p:
            report["archive_difference"] = max(report["archive_difference"], float(abs(truth-p["truth"]).max()))
            for method, published in archive.items():
                by_donor = np.linalg.norm(p[method] - truth, axis=-1) / np.sqrt(len(indices))
                reference = (published["per_donor"] if "per_donor" in published else
                             np.transpose([published[k] for k in ("24h_per_donor", "120h_per_donor")]))
                discrepancy = float(abs(by_donor-reference).max())
                report["max_score_difference"] = max(report["max_score_difference"], discrepancy)
                report["per_donor_items"] += int(by_donor.size)
                table[method] = by_donor.mean(axis=0).tolist()
        report[sub] = table
    cells, paired, present, genes = analysis.load()
    np.testing.assert_array_equal(source, cells.mean(axis=2))
    origin = source[:, 0]
    midpoint = source[:, 1]
    final = source[:, 2]
    chromatin = paired.mean(axis=1)
    n, p = origin.shape
    rows = []
    for pair in itertools.combinations(range(n), 2):
        train = np.setdiff1d(np.arange(n), pair)
        training = cells[train].reshape(-1, p)
        basis = np.linalg.svd(training-training.mean(0), full_matrices=False)[2][:8].T
        proxy, _, _, markers, _, _ = analysis.teacher(cells, paired, present, train)
        latent = analysis.ridge([origin,chromatin], midpoint-origin, train,
                                [origin[list(pair)],chromatin[list(pair)]]) @ basis
        updates = [basis @ analysis.adjust(z, basis[markers], proxy[d,markers], "cone")
                   for z, d in zip(latent, pair)]
        for k, d in enumerate(pair):
            outcomes = {}
            for key, step in zip(("own", "swapped", "training_mean_update"), (
                    updates[k], updates[1-k], basis @ (basis.T @ (midpoint-origin)[train].mean(0)))):
                mid = origin[d] + step
                late = analysis.ridge([midpoint], final-midpoint, train, [mid[None]])[0]
                predicted = mid + basis @ (basis.T @ late)
                outcomes[key] = float(np.linalg.norm(predicted-final[d]) / np.sqrt(p))
            rows.append({"recipient": donorlist[donors[d]], "peer": donorlist[donors[pair[1-k]]], **outcomes})
    report["joint_holdout_swap"] = {
        "observed_donors": n, "training_donors_per_fit": n-2,
        "overlapping_holdout_pairs": len(rows)//2, "rows":rows,
        "mean":{m:float(np.mean([r[m] for r in rows])) for m in ("own","swapped","training_mean_update")},
        "own_better_than_swapped": sum(r["own"] < r["swapped"] for r in rows)
    }
    assert report["max_score_difference"] < 1e-10 and report["archive_difference"] < 1e-10
    return report


if __name__ == "__main__":
    root, old, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(review(root, old), indent=2))
