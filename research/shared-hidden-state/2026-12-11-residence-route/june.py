"""Frozen transfer of whole-day DLA fits to the independent 12-hour pulse."""
import argparse
import csv
from hashlib import md5, sha256
import io
import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm

from fit import readout, second_fraction, set_low_ratio, start_state
from landscape import DAYS, gate, samples


def read_paths(source):
    data, receipt = {}, {}
    document = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    assert document["id"] == 29155286 and document["version"] == 1
    for item in document["files"]:
        raw = (source / item["name"]).read_bytes()
        assert len(raw) == item["size"] and md5(raw).hexdigest() == item["computed_md5"]
        tag = re.fullmatch(r"export_Specimen_001_M1_(D3-5|D[456])[ _](0|12-24) SAG(_+)SOX2.csv", item["name"])
        stage, action, label = tag.groups()
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
        header = next(reader)
        cols = []
        for marker in ("olig2", "nkx22"):
            matching = [i for i, name in enumerate(header)
                        if marker in re.sub(r"\W", "", name.lower())]
            assert len(matching) == 1, (marker, header)
            cols.append(matching[0])
        markers = np.array([[float(r[i]) for i in cols] for r in reader if r])
        assert len(markers) >= 200 and np.isfinite(markers).all()
        data[stage, action, len(label)] = markers
        receipt[item["name"]] = {"rows": len(markers), "sha256": sha256(raw).hexdigest(),
                                 "source_columns": [header[i] for i in cols]}
    assert len(data) == 14
    return data, receipt


def composition(markers, threshold):
    call = markers > threshold
    codes = call[:, 0].astype(int) + 2 * call[:, 1].astype(int)
    return np.bincount(codes, minlength=4) / len(markers)


def study(early, observations, frozen, info, output):
    saved = {"early": early, "truth": observations}
    pred = {}

    def store(name, cut, law):
        paths = np.array([[readout(arr @ expm(t * law)) for t in (0, 1, 2)] for arr in cut])
        pred[name] = paths
        saved["cut_" + name] = cut

    for name in ("constant", "coarse", "coarse_refit", "phase", "phase_tied", "uniform"):
        q = frozen["Q_" + name]
        start = np.array([start_state(x, 0. if q.shape[-1] == 5 else None) for x in early])
        cut = np.stack([start @ expm(.5 * g) for g in q])
        store(name, cut, q[0])
        saved["Q_" + name] = q
        saved["start_" + name] = start
    for name in ("coarse", "phase"):
        q = saved["Q_" + name]
        cut = saved["cut_" + name]
        measured = observations[:, :, 0].copy()
        if name == "phase":
            updated = np.array([[start_state(z, second_fraction(p)) for z, p in zip(y, s)]
                                for y, s in zip(measured, cut)])
            prior = info["phase"]["source_mean_second_fraction"]
            cleared = np.array([[set_low_ratio(p, prior) for p in s] for s in cut])
            store("phase_clear", cleared, q[0])
        else:
            updated = measured
        store(name + "_updated", updated, q[0])

    fixed = pred["coarse"]
    contrast = fixed[1, 0] - fixed[0, 0]
    predicted = np.maximum(0., fixed[0] + contrast[None, ...])
    predicted /= predicted.sum(axis=-1, keepdims=True)
    pred["persist_pulse_offset"] = np.stack([fixed[0], predicted])
    pred["zero_difference"] = np.stack([fixed[0], fixed[0]])
    metrics = {}
    truth_contrast = observations[1] - observations[0]
    for name, p in pred.items():
        # All arrays below have axes arm, time, file label, marker.
        assert np.min(p) >= -1e-12
        assert np.max(abs(p.sum(axis=-1) - 1)) < 2e-12
        error = p[1] - p[0] - truth_contrast.transpose(1, 0, 2)
        f = p - observations.transpose(0, 2, 1, 3)
        metrics[name] = {"branch_rmse": np.sqrt(np.mean(error**2, axis=(1, 2))).tolist(),
                         "fact_rmse": np.sqrt(np.mean(f**2, axis=(0, 2, 3))).tolist()}
        saved["pred_" + name] = p
    np.savez_compressed(output, **saved)
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("old_data", type=Path)
    p.add_argument("new_data", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data, receipt = read_paths(args.new_data)
    original, _ = samples(args.old_data)
    source_scores = json.loads((args.fit / "scores.json").read_text())
    combined = {}
    for held in DAYS:
        source = next(z for z in DAYS if z != held)
        threshold, _ = gate(original, source)
        encoded = {tag: composition(markers, threshold) for tag, markers in data.items()}
        early = np.stack([encoded["D3-5", "0", i] for i in (1, 2)])
        truth = np.array([[[encoded[f"D{d}", a, i] for d in (4, 5, 6)] for i in (1, 2)]
                          for a in ("0", "12-24")])
        label = held + "_01"
        with np.load(args.fit / (label + ".npz"), allow_pickle=False) as fitted:
            score = study(early, truth, fitted, source_scores["folds"][label]["parameters"],
                          args.out / (source + ".npz"))
        combined[source] = {"thresholds": threshold.tolist(), "scores": score,
                            "D3_5_input": early.tolist(),
                            "branch_margins": (truth[1] - truth[0]).mean(axis=0).tolist()}
    report = {"date": "5 June", "input_sha256": receipt, "source_fits": combined}
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
