"""A549 well-level replay with independent joins and an SVD-only reduced-rank ridge."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WELLS = HERE.parents[1] / "2026-12-01-supported-decisions/exposure/wells.npz"
EXPOSURE = HERE.parent / "exposure"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wells_by_condition():
    with np.load(WELLS, allow_pickle=False) as a:
        labels, means, counts = a["labels"], a["mean"], a["count"]
        genes, upstream = a["genes"], str(a["archive_sha256"])
    groups = defaultdict(list)
    for idx, (time, rep, plate, _, _, _) in enumerate(labels):
        groups[(float(time), rep, plate)].append(idx)
    tables = defaultdict(dict)
    control_counts = {}
    for (time, rep, plate), rows in groups.items():
        vehicle = [n for n in rows if labels[n, 4].lower() == "control"]
        total_cells = int(counts[vehicle].sum())
        ref = sum(means[n]*counts[n] for n in vehicle) / total_cells
        control_counts[f"{time}/{rep}/{plate}"] = {"wells":len(vehicle), "cells":total_cells}
        for n in rows:
            _, _, _, well, drug, dose = labels[n]
            if drug.lower() == "control":
                continue
            key = (drug, float(dose))
            table = tables[time, rep]
            assert key not in table
            table[key] = (means[n]-ref, str(plate), str(well))
    return tables, genes, upstream, control_counts


def svd_reduced_ridge(x, y, x_new):
    u, sigma, vh = np.linalg.svd(x, full_matrices=False)
    penalty = np.sum(sigma*sigma) / x.shape[1]
    transformed = (sigma / np.sqrt(sigma*sigma + penalty))[:,None] * (u.T @ y)
    _, _, right = np.linalg.svd(transformed, full_matrices=False)
    target_modes = right[:8].T
    new_ridge_weights = (x_new @ vh.T) * (sigma/(sigma*sigma+penalty))
    return ((new_ridge_weights @ (u.T @ y)) @ target_modes) @ target_modes.T


def fit_and_score():
    tables, genes, upstream, control_counts = wells_by_condition()
    common = sorted(set.intersection(*(set(t) for t in tables.values())))
    drugs = np.array([k[0] for k in common])
    with np.load(EXPOSURE / "controls.npz", allow_pickle=False) as c:
        assert np.array_equal(genes,c["genes"]) and str(c["sha"]) == upstream
        covariances = {label: mat for label,mat in zip(c["rep"],c["cov"])}
        source_cell_counts = {label: int(n) for label,n in zip(c["rep"],c["count"])}
    scores, design = {}, {}
    for source, dest in (("rep1","rep2"),("rep2","rep1")):
        early = np.stack([tables[24,source][k][0] for k in common])
        late_source = np.stack([tables[72,source][k][0] for k in common])
        cov = covariances[source]
        values, modes = np.linalg.eigh(cov)
        basis = modes[:,-8:]
        diagonal = np.sum(basis**2,axis=1)
        perm = np.random.default_rng(20261201).permutation(len(diagonal))
        transforms = {"frozen":(early @ basis) @ basis.T, "scalar":early, "diagonal":early*diagonal,
                      "permuted":(early @ basis[perm]) @ basis[perm].T}
        pred = {name:np.empty_like(early) for name in [*transforms,"dynamic_rrr"]}
        for compound in np.unique(drugs):
            hold = drugs==compound
            assert hold.sum() == 4
            for name,features in transforms.items():
                xx = np.ravel(features[~hold])
                yy = np.ravel(late_source[~hold])
                alpha = max(0.,np.dot(xx,yy)/np.dot(xx,xx))
                pred[name][hold] = features[hold]*alpha
            pred["dynamic_rrr"][hold] = svd_reduced_ridge(early[~hold],late_source[~hold],early[hold])
        # The withheld population's measured late responses first enter at scoring.
        late_test = np.stack([tables[72,dest][k][0] for k in common])
        plate_ids = np.array([tables[72,dest][k][1] for k in common])
        for plate in np.unique(plate_ids):
            select = plate_ids==plate
            scores[f"{source}/{dest}/{plate}"] = {
                name: float(np.mean(np.linalg.norm(arr[select]-late_test[select],axis=1)/np.sqrt(len(genes))))
                for name,arr in pred.items()}
        design[source] = {"genes":len(genes),"conditions":len(common),"drugs":len(set(drugs)),
                          "late_test_wells_per_plate":{plate:int(np.sum(plate_ids==plate)) for plate in np.unique(plate_ids)},
                          "controls_24h_cells":source_cell_counts[source],
                          "rank8_fraction_variance":float(np.sum(values[-8:])/np.sum(values)),
                          "eigenvalue8":float(values[-8]),"eigenvalue9":float(values[-9])}
    return {"scores":scores, "macro":{k:float(np.mean([plate[k] for plate in scores.values()])) for k in next(iter(scores.values()))},
            "design":design, "control_wells":control_counts,"input_files":{"wells.npz":digest(WELLS),"controls.npz":digest(EXPOSURE/"controls.npz")}}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        result = fit_and_score()
    # The reference receipt is opened only after the independent reconstruction and scoring.
    reference = json.loads((EXPOSURE/"e1.json").read_text(encoding="utf8"))
    discrepancy = []
    for row in reference["plates"]:
        key = f'{row["source"]}/{row["target"]}/{row["plate"]}'
        if row["arm"] in result["scores"][key]:
            discrepancy.append(abs(result["scores"][key][row["arm"]]-row["rmse"]))
    assert len(discrepancy)==20 and max(discrepancy)<1e-10
    result["compared_after_scoring"] = {"scores":len(discrepancy),"maximum_absolute_difference":max(discrepancy)}
    (HERE/"e1-independent.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:result[k] for k in ("macro","scores","design","compared_after_scoring")},indent=2))
