"""Independently reconstruct predictions and score every released outer fold."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "2026-12-02-joint-dynamics" / "state" / "bmmc.npz"


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_key(value, expected):
    assert math.isclose(value, expected, rel_tol=0, abs_tol=2e-12), (value, expected)


def standardize(x, train):
    scale = np.std(x[train], axis=0)
    scale[scale <= 1e-8] = 1
    return np.subtract(x, np.average(x[train], axis=0)) / scale


def predict(rna, adt, outcome, train, test, basis, penalty):
    x = standardize(np.c_[rna, adt], train)

    def design(z):
        if basis == "linear":
            return z
        bounded = np.clip(z, -4, 4)
        terms = [z, bounded * bounded]
        if basis in {"within", "cross"}:
            products = [bounded[:, i] * bounded[:, j] for i in range(z.shape[1]) for j in range(i+1, z.shape[1])
                        if basis == "cross" or (i < rna.shape[1]) == (j < rna.shape[1])]
            terms.extend(products)
        return standardize(np.column_stack(terms), train)

    a = design(x)
    center = a[train].mean(axis=0)
    at = a[train] - center
    average = outcome[train].mean(axis=0)
    coef = np.linalg.solve(at.T @ at + np.eye(at.shape[1]) * (len(train) * penalty), at.T @ (outcome[train] - average))
    return average + (a[test] - center) @ coef


def verify():
    original, raw, errors = (np.load(path) for path in (OLD, HERE / "adt_counts.npz", HERE / "cell_errors.npz"))
    result = read("results.json")
    receipt = read("source.json")
    assert digest(OLD) == receipt["original_panel_sha256"]
    assert digest(HERE / "adt_counts.npz") == receipt["counts_sha256"]
    for key in ("rows", "site", "donor"):
        assert np.array_equal(original[key], errors[key])
    assert np.array_equal(original["rows"], raw["rows"])
    assert np.array_equal(original["proteins"], raw["proteins"])
    site, donor = original["site"], original["donor"]
    rna, adt = original["rna"].astype(np.float64), raw["counts"].astype(np.float64)
    gene = {name: i for i, name in enumerate(original["genes"])}
    protein = {name: i for i, name in enumerate(original["proteins"])}
    target = result["target_names"]
    allowed = {x for group in result["adt_groups"] for x in group}
    assert len(target) == 110 and len(allowed) == 24 and set(target) | allowed == protein.keys()
    y = adt[:, [protein[t] for t in target]]
    endpoints = {"log_count": np.log(y + 1), "target_only_library": np.log1p(y * 1000 / np.maximum(y.sum(axis=1)[:, None], 1))}
    scores = {}
    models_checked = donor_checks = 0
    largest_error = 0.0
    for endpoint, folds in result["endpoints"].items():
        scores[endpoint] = {}
        for held_site, fold in folds.items():
            test = [i for i, s in enumerate(site) if s == held_site]
            excluded = set(donor[test])
            train = [i for i, (s, d) in enumerate(zip(site, donor)) if s != held_site and d not in excluded]
            assert len(train) == fold["train_n"] == 2400 and len(test) == fold["test_n"] == 1200
            assert sorted(set(donor[train])) == fold["train_donors"]
            assert sorted(set(site[train])) == fold["dev_sites"]
            outcome = endpoints[endpoint]
            for name, model in fold["models"].items():
                use = fold["models"]["r3_RNA16_ADT8"] if name.endswith("_shuffled") else model
                if name == "mean":
                    pred = outcome[train].mean(axis=0)
                else:
                    assert set(use["adt"]) <= allowed
                    for candidate in use["grid"]:
                        check_key(candidate["dev_rmse"], math.fsum(candidate["inner_site_rmse"]) / 3)
                    selected = use["selected"]
                    assert selected == min(use["grid"], key=lambda row: row["dev_rmse"])
                    selected_rna = rna[:, [gene[g] for g in use["genes"]]]
                    selected_adt = np.log1p(adt[:, [protein[p] for p in use["adt"]]])
                    if name.endswith("_load"):
                        selected_adt = selected_adt.mean(axis=1)[:, None]
                    if name.endswith("_shuffled"):
                        shuffled = selected_adt.copy()
                        for d in sorted(excluded):
                            idx = sorted((i for i in test if donor[i] == d), key=lambda i: selected_adt[i].mean())
                            for start in range(0, 400, 40):
                                block = idx[start:start+40]
                                shuffled[block] = selected_adt[block[20:] + block[:20]]
                        selected_adt = shuffled
                    pred = predict(selected_rna, selected_adt, outcome, train, test, selected["basis"], selected["penalty"])
                delta = pred - outcome[test]
                mse = np.einsum("ij,ij->i", delta, delta) / len(target)
                saved = errors[f"{endpoint}/{held_site}/{name}"]
                difference = float(np.max(np.abs(mse - saved)))
                assert difference < 1e-10, (endpoint, held_site, name, difference)
                largest_error = max(largest_error, difference)
                per_donor = {}
                for d in sorted(excluded):
                    group = [float(error) for error, i in zip(mse, test) if donor[i] == d]
                    per_donor[d] = math.sqrt(math.fsum(group) / len(group))
                    check_key(per_donor[d], model["test_donor_rmse"][d])
                    donor_checks += 1
                per_site = math.fsum(per_donor.values()) / len(per_donor)
                check_key(per_site, model["test_site_rmse"])
                scores[endpoint].setdefault(name, {})[held_site] = per_site
                models_checked += 1
    for models in scores.values():
        for per_site in models.values():
            per_site["macro_rmse"] = math.fsum(per_site.values()) / len(per_site)
    return {"model_site_checks": models_checked, "model_site_donor_checks": donor_checks,
            "max_abs_cell_mse_difference": largest_error, "test_scores": scores}


if __name__ == "__main__":
    receipt = verify()
    (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(receipt["model_site_checks"], receipt["model_site_donor_checks"], receipt["max_abs_cell_mse_difference"])
