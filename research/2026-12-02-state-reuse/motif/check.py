"""Read only the three processed WT motif files and audit shared labels."""

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FILES = {
    "CtcfWT29": (54896099, 26225630, "65fe261ce00c0fbb463a196c0562e6d5"),
    "Arid1aWTC3": (54896090, 39403641, "2d87942cf9a1074d3387ba58a202738a"),
    "Arid1aWTD3": (54896096, 36403089, "86976d6cf895fa156fcd14a559154f7e"),
}


def annotation(group):
    categories = group["categories"].asstr()[:]
    codes = group["codes"][:]
    assert np.all(codes >= 0)
    return categories[codes]


def read_sample(entry):
    sample, (file_id, expected_bytes, expected_md5) = entry
    last_byte = expected_bytes - 1
    url = f"https://api.figshare.com/v2/file/download/{file_id}?slice=0-{last_byte}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{last_byte}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                assert response.status == 206
                assert response.headers.get("Content-Range") == f"bytes 0-{last_byte}/{expected_bytes}"
                payload = response.read(expected_bytes + 1)
            break
        except (OSError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    digest = hashlib.md5(payload).hexdigest()
    assert len(payload) == expected_bytes
    assert digest == expected_md5
    with h5py.File(io.BytesIO(payload), "r") as source:
        celltype = annotation(source["obs/final.celltype"])
        barcodes = source["obs/_index"].asstr()[:]
        motif = source["var/_index"].asstr()[:]
        x = source["X"][:]
        deviation = source["layers/deviations"][:]
        assert x.shape == deviation.shape == (len(celltype), len(motif))
        assert len(set(barcodes)) == len(barcodes)
        assert len(set(motif)) == len(motif)
        assert np.isfinite(x).all() and np.isfinite(deviation).all()
    print(f"Verified {sample}: {x.shape[0]} cells, {x.shape[1]} motif columns", flush=True)
    return sample, {
        "x": x,
        "deviation": deviation,
        "y": celltype,
        "features": motif,
        "receipt": {"file_id": file_id, "bytes": expected_bytes, "md5": digest},
    }


def evaluate(samples):
    common_features = sorted(set.intersection(*(set(s["features"]) for s in samples.values())))
    output_labels = sorted(set.union(*(set(s["y"]) for s in samples.values())))
    assert common_features and len(output_labels) >= 2
    for s in samples.values():
        column = {key: i for i, key in enumerate(s["features"])}
        columns = [column[feature] for feature in common_features]
        s["selected_x"] = s["x"][:, columns]
        s["selected_deviation"] = s["deviation"][:, columns]

    output = {"common_feature_count": len(common_features), "labels": output_labels, "folds": {}}
    for held_out, test in samples.items():
        train = [data for name, data in samples.items() if name != held_out]
        y = np.concatenate([data["y"] for data in train])
        test_y = test["y"]
        train_classes, train_support = np.unique(y, return_counts=True)
        fold_labels = sorted(set(test_y))
        baseline = np.repeat(train_classes[train_support.argmax()], len(test_y))
        fold = {
            "train_cells": len(y),
            "test_cells": len(test_y),
            "test_labels_absent_from_train": sorted(set(test_y) - set(train_classes)),
            "test_label_counts": dict(zip(*np.unique(test_y, return_counts=True), strict=True)),
            "training_majority_accuracy": accuracy_score(test_y, baseline),
            "training_majority_balanced_accuracy": balanced_accuracy_score(test_y, baseline),
        }
        for matrix in ("selected_x", "selected_deviation"):
            train_x = np.vstack([data[matrix] for data in train])
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
            )
            model.fit(train_x, y)
            prediction = model.predict(test[matrix])
            fold[matrix] = {
                "accuracy": accuracy_score(test_y, prediction),
                "balanced_accuracy": balanced_accuracy_score(test_y, prediction),
                "macro_f1": f1_score(test_y, prediction, labels=fold_labels, average="macro"),
                "confusion_true_rows": confusion_matrix(test_y, prediction, labels=output_labels).tolist(),
            }
        output["folds"][held_out] = fold
    return output


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as executor:
        samples = dict(executor.map(read_sample, FILES.items()))
    output = {
        "figshare_doi": "10.6084/m9.figshare.29169602.v1",
        "sources": {name: sample["receipt"] for name, sample in samples.items()},
        "scores": evaluate(samples),
    }
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(output, indent=2, default=lambda x: x.item()) + "\n", encoding="utf-8")
    print(path)
