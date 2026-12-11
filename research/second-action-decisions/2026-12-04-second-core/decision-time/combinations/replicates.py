"""Estimate projection coverage using RNA records disjoint from the learned axes."""
from pathlib import Path
import json
import numpy as np
import combinations as c
import transport


def samples(genes):
    result = {}
    for line in c.LINES:
        table, labels = c.read_one(line, set(genes))
        matrix = np.stack([table[g] for g in genes])
        for i, (p, h, r) in enumerate(labels):
            assert (line, p, int(h), r) not in result
            result[line, p, int(h), r] = matrix[:, i]
    return result


def residual(data, line, pair, hour, rep):
    raw = lambda p: data[line, p, hour, rep]
    return raw(pair) - raw(pair[0]) - raw(pair[1]) + raw("DMSO")


def basis(columns):
    u, s, _ = np.linalg.svd(np.stack(columns, axis=1), full_matrices=False)
    return u[:, s > s[0] * 1.e-10]


def coverage(data, line, pair):
    output = {}
    for r in "ABC":
        s, t = (v for v in "ABC" if v != r)
        targets = [residual(data, line, pair, 24, v) for v in (s, t)]
        mono = [data[line, a, 24, r] - data[line, "DMSO", 24, r] for a in pair]
        alt_line = next(l for l in c.LINES if l != line)
        other = [p for p in c.PAIRS if p != pair]
        rng = np.random.default_rng(193 + ord(r))
        bins = np.array_split(np.argsort(data[line, "DMSO", 24, r]), 10)
        perm = np.arange(len(mono[0]))
        for inds in bins:
            perm[inds] = rng.permutation(inds)
        cases = {
            "single-drug axes": [mono],
            "permuted single-drug axes": [[v[perm] for v in mono]],
            "own 12h combination": [mono + [residual(data, line, pair, 12, r)]],
            "other background 12h combination": [mono + [residual(data, alt_line, pair, 12, r)]],
            "other pair 12h combination": [mono + [residual(data, line, p, 12, r)] for p in other],
            "other pairs 24h library": [mono + [residual(data, line, p, 24, r) for p in other]],
        }
        for key, sets in cases.items():
            numerators = []
            for cols in sets:
                q = basis(cols)
                a, b = [q.T @ v for v in targets]
                numerators.append(a @ b)
            output.setdefault(key, []).append((np.mean(numerators), targets[0] @ targets[1]))
    result = {}
    for key, rotations in output.items():
        top, bottom = np.sum(rotations, axis=0)
        assert bottom > 0
        result[key] = {"fraction": float(top / bottom), "inner_products": rotations}
    return result


def references(D, k, observed):
    line, pair = k
    a, b = [D[line, drug][-1] for drug in pair]
    # Order-invariant basis; coefficients are fixed without seeing the target endpoints.
    features = [a + b, (a - b) * np.sign(np.mean(a * a) - np.mean(b * b))]
    if observed:
        features.append(D[k][-2] - sum(D[line, drug][-2] for drug in pair))
    return features


def predict(D, k, training, observed):
    x, y = [], []
    for j in training:
        cols = references(D, j, observed)
        x.append(np.stack(cols, axis=1))
        y.append(D[j][-1] - cols[0])
    coef = c.ridge(x, y, 0.1)
    cols = references(D, k, observed)
    return cols[0] + np.stack(cols, axis=1) @ coef, coef


def run():
    D, genes, _ = c.load()
    data = samples(genes)
    keys = [(l, p) for l in c.LINES for p in c.PAIRS]
    numbers, arrays = {}, {}
    for k in keys:
        tag = ":".join(k)
        numbers[tag] = {"replicate_coverage": coverage(data, *k), "prediction": {}}
        train = [j for j in keys if j[1] != k[1]]
        for mode in ("parallel library", "12h hold"):
            d = transport.cutoff(D, mode)
            for obs in (False, True):
                vec, weights = predict(d, k, train, obs)
                method = "direct restart" if obs else "direct"
                fit = c.fit(method, d, train, 12., .1)
                direct = c.predict(method, d, k, 12., fit)[0]
                name = mode + (" measured" if obs else " open")
                for label, val in (("axes", vec), ("direct", direct)):
                    arrays[tag + "/" + name + "/" + label] = val
                    numbers[tag]["prediction"][name + "/" + label] = c.rmse(val - D[k][-1])
                arrays[tag + "/" + name + "/axes coefficients"] = weights
    fractions = [v["replicate_coverage"] for v in numbers.values()]
    pred = [v["prediction"] for v in numbers.values()]
    means = {m: np.mean([v[m]["fraction"] for v in fractions]) for m in fractions[0]}
    errors = {m: np.mean([v[m] for v in pred]) for m in pred[0]}
    Path("replicates.json").write_text(json.dumps({"coverage":means, "mean_rmse":errors, "conditions":numbers},indent=2))
    np.savez_compressed("replicate-results.npz", **arrays)
    print(json.dumps({"coverage":means, "mean_rmse":errors}, indent=2))


if __name__ == "__main__":
    run()
