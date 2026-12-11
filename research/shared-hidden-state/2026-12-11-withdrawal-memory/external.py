"""Cross-study test of a frozen, off-axis history direction in withdrawal RNA."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import minimize_scalar

from memory import HISTORY, TIMES, load_data, weight


RECEIPT = {
    "Jain_counts.xlsx": "f0676b52a35c5e9f94e088b09fe1f9c98d452ac8b8fa59295d764e81b844b412",
    "Jain_key.xlsx": "eead68a4a1cd53c0877bd6696f5e293f0ea09e7f0876c03707c5862c6023a2d2",
    "Homo_sapiens.gene_info.gz": "151e98c1694199df75abca5ab088b5e0d10055266c7f6d8e3e7fe440481c0eaf",
}
EXTERNAL_CLOCK = np.array([0, 6, 12])


def jain(source):
    for name, digest in RECEIPT.items():
        assert sha256((source/name).read_bytes()).hexdigest() == digest
    workbook = load_workbook(source/"Jain_key.xlsx", read_only=True, data_only=True)
    key = {}
    age = None
    for _, _, text, tube, label in workbook.active.values:
        if text and re.match(r"\d+ days", text):
            age = int(text.split()[0])
        if tube and label and re.match(r"\d", label):
            day, kind, rep = re.fullmatch(r"(\d+)\s*day\s*([vt])-([12])", label).groups()
            key[tube] = (age, int(day), kind, int(rep))
    workbook.close()
    assert len(key) == 32
    workbook = load_workbook(source/"Jain_counts.xlsx", read_only=True, data_only=True)
    table = iter(workbook.active.values)
    header = next(table)
    counts = Counter(x for x in header[7:] if x is not None)
    ambiguous = sorted(label for label in key if counts[label] > 1)
    unkeyed = sorted(label for label in counts if label not in key)
    assert ambiguous == ["I1", "P2"] and unkeyed == ["A"]
    records = sorted((r[0], r[7:]) for r in table if r[4] == "Endogenous")
    workbook.close()
    symbols = np.array([symbol for symbol, _ in records])
    assert len(set(symbols)) == len(symbols) == 125
    profiles = {}
    for idx, tube in enumerate(header[7:]):
        if tube in key and counts[tube] == 1:
            values = np.asarray([r[idx] for _, r in records], dtype=float)
            assert np.min(values) >= 0 and np.all(np.isfinite(values))
            profiles[key[tube]] = np.log2(1+values)
    series = {}
    for condition in ("raw", "vehicle_corrected"):
        trajectory = np.empty((2, 2, len(EXTERNAL_CLOCK), len(symbols)))
        for i, age in enumerate((13, 22)):
            for j, day in enumerate(EXTERNAL_CLOCK):
                vehicle = [profiles[t] for t in profiles if t[:3] == (age, day, "v")]
                assert len(vehicle) == (1 if age == 22 and day == 0 else 2)
                average = np.mean(vehicle, axis=0) if condition == "vehicle_corrected" else 0.
                for k, rep in enumerate((1, 2)):
                    trajectory[k, i, j] = profiles[age, day, "t", rep]-average
        series[condition] = trajectory
    return symbols, series, dict(ambiguous=ambiguous, unkeyed=unkeyed, unambiguous=len(profiles))


def matched_ids(source, symbols, universe):
    ids = defaultdict(list)
    lookup = set(universe)
    with gzip.open(source/"Homo_sapiens.gene_info.gz", "rt", encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["GeneID"] in lookup:
                ids[row["Symbol"]].append(row["GeneID"])
    gene_indices, panel_indices = [], []
    for i, symbol in enumerate(symbols):
        if len(ids[symbol]) == 1:
            idx, = np.flatnonzero(universe == ids[symbol][0])
            gene_indices.append(idx)
            panel_indices.append(i)
    return gene_indices, panel_indices


def rms(array):
    return np.sqrt(np.mean(array**2, axis=-1))


def angle(x, y):
    numerator = np.sum(x*y, axis=-1)
    return numerator/np.maximum(np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1), 1e-12)


def structure(contrast):
    initial = contrast[:, 0]
    scaling = np.sum(contrast*initial[:, None], axis=-1)/np.sum(initial**2, axis=-1)[:, None]
    residual = contrast-scaling[..., None]*initial[:, None]
    return dict(cut_agreement=float(angle(*initial)),
                future_agreement=angle(*contrast[:, 1:]),
                orthogonal_agreement=angle(*residual[:, 1:]),
                relative_orthogonal_error=rms(residual[:, 1:])/rms(contrast[:, 1:]),
                signed_scaling=scaling[:, 1:])


def frozen_models(panel, genome_idx, external):
    train_cut = np.stack([np.stack([panel[r]["on"][age][genome_idx]-panel[r]["untreated"][genome_idx]
                                  for age in HISTORY]) for r in (1, 2)])/np.log(2)
    train_off = np.stack([np.stack([panel[r]["off"][age][:, genome_idx] for age in HISTORY])
                          for r in (1, 2)])/np.log(2)
    seen = train_off[:, 1]-train_off[:, 0]
    at = train_cut[:, 1]-train_cut[:, 0]
    result = minimize_scalar(lambda k: np.mean((seen-at[:, None]*np.exp(-k*TIMES)[None, :, None])**2),
                             bounds=(0., 2.), method="bounded")
    assert result.success
    rate = result.x
    _, _, span = np.linalg.svd(at, full_matrices=False)
    orthogonal = seen-(seen@span.T)@span
    _, _, directions = np.linalg.svd(orthogonal.reshape(-1, len(genome_idx)), full_matrices=False)
    vector = directions[0]
    query = at.mean(0)
    query /= np.dot(query, query)
    tau = 4.
    start = external[:, 1, 0]-external[:, 0, 0]
    future = EXTERNAL_CLOCK[1:]
    simple = start[:, None]*np.exp(-rate*future)[None, :, None]
    observed = external[:, 1, 1:]-external[:, 0, 1:]
    template = np.stack([np.interp(future, TIMES, g) for g in seen.mean(0).T], axis=1)
    predict = {"zero": np.zeros_like(simple), "persist": np.broadcast_to(start[:, None], observed.shape),
               "direct_template": np.broadcast_to(template, observed.shape), "decay": simple}
    weights = {}
    for mode in ("clock", "cut_score"):
        if mode == "clock":
            known = np.full(2, np.exp(-4/tau)-np.exp(-10/tau))
            new = np.full(2, np.exp(-13/tau)-np.exp(-22/tau))
        else:
            known = at@query
            new = start@query
        gram = known[:, None]*weight(rate, tau, TIMES)[None, :]
        coefficient = np.sum(gram*(orthogonal@vector))/(np.sum(gram**2)+0.12)
        fit = new[:, None]*weight(rate, tau, future)[None, :]*coefficient
        predict[mode] = simple + fit[..., None]*vector
        weights[mode] = float(coefficient)
    results = {name: dict(rmse=rms(value-observed), cosine=angle(value, observed))
               for name,value in predict.items()}
    model = dict(rate=float(rate), direction=vector, query=query, weights=weights,
                 truth=observed, initial=start, forecasts=predict)
    return results, model


def cross_repeat(contrast):
    """Fit the same two-axis map once, then compare 0 h rollout and 6 d update."""
    result = {}
    archives = {}
    for test in (0, 1):
        train = contrast[1-test]
        truth = contrast[test]
        u = train[0]/np.linalg.norm(train[0])
        orthogonal = train[1:]-(train[1:]@u)[:, None]*u
        _, _, right = np.linalg.svd(orthogonal, full_matrices=False)
        v = right[0]
        np.testing.assert_allclose(u@v, 0., atol=1e-12, rtol=0)
        x, y = train[:-1], train[1:]
        rho = np.clip(np.sum(x*y)/np.sum(x*x), 0.05, 1.)
        predictors = (x@u)*rho*6
        coefficient = np.sum(predictors*((y-rho*x)@v))/(np.sum(predictors**2)+0.12)

        def advance(state, time):
            factor = rho**(time/6)
            return factor*(state+time*coefficient*(state@u)*v)

        first = advance(truth[0], 6)
        late = advance(first, 6)
        np.testing.assert_allclose(late, advance(truth[0], 12), atol=1e-12, rtol=0)
        fields = {
            "template": train[2],
            "direct_open": train[2]+truth[0]-train[0],
            "direct_measured": train[2]+truth[1]-train[1],
            "decay_open": rho**2*truth[0],
            "decay_measured": rho*truth[1],
            "coupled_open": late,
            "coupled_measured": advance(truth[1], 6),
            "coupled_foreign": advance(train[1], 6),
        }
        result[str(test+1)] = {k: float(rms(yhat-truth[2])) for k,yhat in fields.items()}
        result[str(test+1)]["open_step6"] = float(rms(first-truth[1]))
        archives[str(test+1)] = dict(predictions=fields, truth=truth, train=train, retained=float(rho),
                                     coefficient=float(coefficient), start_axis=u, target_axis=v)
    return result, archives


def serial(x):
    return x.tolist()


def main(geo, source, out):
    symbols, external, audit = jain(source)
    genes, panel = load_data(geo)
    reference, indices = matched_ids(source, symbols, genes)
    results = dict(coverage=audit, matched=int(len(indices)), full_panel={}, overlap={})
    models = {}
    for scale, trajectory in external.items():
        difference = trajectory[:, 1]-trajectory[:, 0]
        results["full_panel"][scale] = structure(difference)
        results["overlap"][scale] = structure((trajectory[:, 1]-trajectory[:, 0])[..., indices])
        results["overlap"][scale]["transfer"], models[scale] = frozen_models(panel, reference, trajectory[..., indices])
        results["full_panel"][scale]["update"], models[scale]["update"] = cross_repeat(difference)
    out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(results, default=serial, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (out/"forecasts.json").write_text(json.dumps(dict(symbols=symbols[indices], models=models), default=serial,
                                                  allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
