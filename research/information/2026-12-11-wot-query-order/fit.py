"""Source-frozen, bidirectional transfer of observable RNA query order."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize


PREFIX = (0, 2, 4, 6, 8)
FUTURE = (10, 12, 16)
ACTIONS = ("serum", "2i")
GRID = tuple((a, t) for a in ACTIONS for t in FUTURE)
SIZE = 6


def group(values, catalog, run, action, day):
    return np.array([values[s["sample"]] for s in catalog
                     if (s["run"], s["action"], s["day"]) == (run, action, day)])


def load_libraries(data):
    entries = json.loads((data / "manifest.json").read_text())
    annotation = {s["sample"]: np.load(data / f"{s['sample']}_genes.npy") for s in entries}
    common = sorted(set.intersection(*(set(g) for g in annotation.values())))
    matrices = {}
    for key, genes in annotation.items():
        idx = {gene: i for i, gene in enumerate(genes)}
        matrix = sparse.load_npz(data / f"{key}.npz")
        matrices[key] = matrix[:, [idx[gene] for gene in common]].tocsr()
    return entries, np.array(common), matrices


def representation(matrices, catalog, source):
    source_keys = [s["sample"] for s in catalog if s["run"] == source]
    means = np.array([np.asarray(matrices[k].mean(axis=0)).ravel() for k in source_keys])
    second = np.array([np.asarray(matrices[k].power(2).mean(axis=0)).ravel() for k in source_keys])
    center = means.mean(axis=0).astype(float)
    variance = np.maximum(0, second.mean(axis=0) - center ** 2)
    ranked = np.argsort(-variance, kind="stable")[:288].reshape(32, 9)
    # Spread the held-query panels across the same source-variance ranges.
    indices = np.concatenate([ranked[:, :5].ravel(), ranked[:, 5:7].ravel(), ranked[:, 7:].ravel()])
    scaled = {k: (x[:, indices].toarray() - center[indices]) / np.maximum(.25, np.sqrt(variance[indices]))
              for k, x in matrices.items()}
    features = {k: x[:, :160] for k, x in scaled.items()}
    means = {k: x.mean(axis=0) for k, x in features.items()}
    axis = (group(means, catalog, source, "Dox", 8).mean(axis=0)
            - group(means, catalog, source, "Dox", 0).mean(axis=0))
    axis /= np.linalg.norm(axis)
    before = [features[s["sample"]] for s in catalog if s["run"] == source and s["action"] == "Dox"]
    stacked = np.concatenate([x / np.sqrt(len(x)) for x in before], axis=0)
    orthogonal = stacked - np.outer(stacked @ axis, axis)
    _, eigenvectors = np.linalg.eigh(orthogonal.T @ orthogonal)
    transverse = eigenvectors[:, -1]
    if transverse[np.argmax(np.abs(transverse))] < 0:
        transverse = -transverse
    coords = {k: np.column_stack((x @ axis, x @ transverse)) for k, x in features.items()}
    anchors = np.concatenate([coords[s["sample"]] for s in catalog
                              if s["run"] == source and s["action"] == "Dox"])
    edges = np.quantile(anchors[:, 0], [1 / 3, 2 / 3])
    mid = np.median(anchors[:, 1])
    labels = {k: 2 * np.searchsorted(edges, x[:, 0]) + (x[:, 1] > mid) for k, x in coords.items()}
    hist = {k: np.bincount(state, minlength=SIZE) / len(state) for k, state in labels.items()}
    reads = {k: x[:, 160:].mean(axis=0) for k, x in scaled.items()}
    sums = np.zeros((SIZE, 128))
    mass = np.zeros(SIZE)
    for key in source_keys:
        state = labels[key]
        np.add.at(sums, state, scaled[key][:, 160:] / len(state))
        mass += hist[key]
    assert np.min(mass) > 0
    return indices, hist, reads, sums / mass[:, None]


def stochastic_fit(initial, objective):
    n = initial.shape[1]
    constraints = np.kron(np.eye(initial.shape[0]), np.ones((1, n)))
    fit = minimize(objective, initial.ravel(), method="SLSQP", jac=True,
                   bounds=[(0.0, 1.0)] * initial.size,
                   constraints={"type": "eq", "fun": lambda x: constraints @ x - 1,
                                "jac": lambda x: constraints},
                   options={"ftol": 1e-10, "maxiter": 700})
    assert fit.success, fit.message
    kernel = fit.x.reshape(initial.shape)
    assert np.min(kernel) >= -1e-10 and np.max(np.abs(kernel.sum(axis=1) - 1)) < 1e-10
    return kernel


def fit_dynamics(examples):
    ident = np.eye(SIZE)
    max_step = max(n for _, n, _ in examples)

    def objective(flat):
        kernel = flat.reshape(SIZE, SIZE)
        powers = [ident]
        for _ in range(max_step):
            powers.append(powers[-1] @ kernel)
        delta = kernel - ident
        mse = 0.003 * np.sum(delta ** 2)
        gradient = 0.003 * delta
        for p, steps, observed in examples:
            error = p @ powers[steps] - observed
            mse += (error @ error) / len(examples)
            for k in range(steps):
                gradient += np.outer(p @ powers[k], powers[steps - k - 1] @ error) / len(examples)
        return mse, 2 * gradient.ravel()

    return stochastic_fit(0.8 * ident + 0.2 / SIZE, objective)


def contrast_matrix(catalog, source, reads):
    endpoints = [group(reads, catalog, source, a, day)[:, :64] for a, day in GRID]
    pairs = [(i, i + 3) for i in range(3)] + [(0, 1), (1, 2), (3, 4), (4, 5)]
    ref = []
    for left, right in pairs:
        low = endpoints[right].min(axis=0) - endpoints[left].max(axis=0)
        high = endpoints[right].max(axis=0) - endpoints[left].min(axis=0)
        ref.append(np.where(low > .05, 1, np.where(high < -.05, -1, 0)))
    return np.array(pairs), np.array(ref)


def order_terms(pairs, direction, decoder):
    terms = []
    for (left, right), row in zip(pairs, direction):
        for gene in np.flatnonzero(row):
            vector = np.zeros((len(GRID), SIZE))
            vector[right] = row[gene] * decoder[:, gene]
            vector[left] = -vector[right]
            terms.append(vector.ravel())
    return np.array(terms)


def project(initial, mapping, table, terms, weight):
    signed = mapping @ terms.T
    flat_initial = initial.ravel()

    def objective(flat):
        discrepancy = flat @ mapping - table.ravel()
        movement = flat - flat_initial
        violation = np.minimum(flat @ signed, 0)
        loss = np.mean(discrepancy ** 2) + 0.002 * np.mean(movement ** 2)
        grad = discrepancy @ mapping.T / discrepancy.size + 0.002 * movement / movement.size
        if weight:
            loss += weight * np.mean(violation ** 2)
            grad += weight * (violation @ signed.T) / violation.size
        return loss, 2 * grad

    return stochastic_fit(initial, objective)


def score(predicted, actual, pcut):
    delta = predicted[3:] - predicted[:3]
    true_delta = actual[3:] - actual[:3]
    step = np.array([predicted[1] - predicted[0], predicted[2] - predicted[1],
                     predicted[4] - predicted[3], predicted[5] - predicted[4]])
    true_step = np.array([actual[1] - actual[0], actual[2] - actual[1],
                          actual[4] - actual[3], actual[5] - actual[4]])
    error = predicted - actual
    rmse = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return {
        "branch": rmse(delta - true_delta),
        "endpoint": rmse(error),
        "late_change": rmse(step - true_step),
        "cut_to_end_change": rmse(error + pcut),
        "branch_each_horizon": [rmse(a - b) for a, b in zip(delta, true_delta)],
    }


def evaluate(catalog, genes, matrices, source, target, out):
    selected, hist, reads, decoder = representation(matrices, catalog, source)
    use = lambda values, run, action, day: group(values, catalog, run, action, day).mean(axis=0)
    p = lambda run, action, day: use(hist, run, action, day)
    measured = lambda run, action, day: use(reads, run, action, day)
    prefix = fit_dynamics([(p(source, "Dox", a), 1, p(source, "Dox", b))
                           for a, b in zip(PREFIX[:-1], PREFIX[1:])])
    tails = []
    for action in ACTIONS:
        examples = [(p(source, "Dox", 8), (end - 8) // 2, p(source, action, end)) for end in FUTURE]
        examples += [(p(source, action, a), (b - a) // 2, p(source, action, b))
                     for a, b in zip(FUTURE[:-1], FUTURE[1:])]
        tails.append(fit_dynamics(examples))
    operators = np.array([np.linalg.matrix_power(k, (t - 8) // 2) for k in tails for t in FUTURE])
    source_start, target_start = [p(run, "Dox", 6) for run in (source, target)]
    target_cut = p(target, "Dox", 8)
    source_table = np.array([measured(source, a, t) for a, t in GRID])
    actual = np.array([measured(target, a, t) for a, t in GRID])
    observed_cut = measured(target, "Dox", 8)
    base = (source_start @ prefix) @ operators
    mapping = np.einsum("i,hjk->ijhk", source_start, operators).reshape(SIZE ** 2, -1)
    pairs, direction = contrast_matrix(catalog, source, reads)
    _, target_direction = contrast_matrix(catalog, target, reads)
    terms = order_terms(pairs, direction, decoder)
    rng = np.random.default_rng(491)
    shuffled = direction.copy()
    for row in shuffled:
        idx = np.flatnonzero(row)
        row[idx] = rng.permutation(row[idx])
    control = order_terms(pairs, shuffled, decoder)
    assert len(terms) > 0 and len(control) == len(terms)
    assert np.allclose(prefix.ravel() @ mapping, base.ravel())
    source_cut = p(source, "Dox", 8)
    predictions = {}
    cuts = {}
    saved = {"prefix": prefix, "tails": np.array(tails), "decoder": decoder, "genes": genes[selected],
             "source_direction": direction, "target_direction": target_direction, "actual": actual,
             "real_cut": observed_cut, "target_start": target_start, "target_cut": target_cut,
             "operators": operators, "source_start": source_start}
    order = {}
    for name, active_terms, weight in (("no_order", terms, 0), ("order", terms, 1),
                                       ("strong_order", terms, 10), ("shuffled", control, 1)):
        kernel = project(prefix, mapping, base, active_terms, weight)
        cut = target_start @ kernel
        cuts[name] = cut @ decoder
        predictions[name] = (cut @ operators) @ decoder
        current = (source_start @ kernel) @ operators
        order[name] = {"violations_source": int(np.sum(terms @ current.ravel() < 0)),
                       "source_state_displacement": float(np.sqrt(np.mean((base - current) ** 2))),
                       "target_cut_displacement": float(np.linalg.norm(cut - target_start @ prefix))}
        saved[f"prefix_{name}"] = kernel
        saved[f"cached_{name}"] = cut
    endpoint = project(base, np.eye(base.size), base, terms, 1)
    tangent = (target_start @ prefix) @ operators
    transported = np.array([project(row[None, :], np.eye(SIZE), row[None, :],
                                    np.ones((1, SIZE)), 0)[0]
                            for row in tangent + endpoint - base])
    predictions["endpoint_calibration"] = transported @ decoder
    cuts["endpoint_calibration"] = cuts["no_order"]
    predictions["cut_update"] = (target_cut @ operators) @ decoder
    cuts["cut_update"] = target_cut @ decoder
    predictions["source_template"] = source_table
    cuts["source_template"] = measured(source, "Dox", 8)
    for mode, day, target_state, source_state in (
        ("open", 6, target_start, source_start), ("updated", 8, target_cut, source_cut)
    ):
        for label, shift in (
            ("same_state", (target_state - source_state) @ decoder),
            ("all_rna", measured(target, "Dox", day) - measured(source, "Dox", day)),
        ):
            name = f"direct_{mode}_{label}"
            predictions[name] = source_table + shift
            cuts[name] = measured(source, "Dox", 8) + shift
    full_scores = {}
    for key, estimate in predictions.items():
        saved[f"prediction_{key}"] = estimate
        saved[f"cut_{key}"] = cuts[key]
        anchor = cuts[key] - observed_cut
        full_scores[key] = {"order_panel": score(estimate[:, :64], actual[:, :64], anchor[:64]),
                            "held_rna": score(estimate[:, 64:], actual[:, 64:], anchor[64:])}
    np.savez_compressed(out / f"{source}_to_{target}.npz", **saved)
    present = direction != 0
    both = present & (target_direction != 0)
    return {
        "source_direction_count": int(present.sum()),
        "direction_count_by_contrast": present.sum(axis=1).tolist(),
        "target_direction_recovered": int(np.sum(both & (direction == target_direction))),
        "target_direction_reversed": int(np.sum(both & (direction == -target_direction))),
        "target_direction_unclear": int(np.sum(present & ~both)),
        "fits": order,
        "scores": full_scores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    catalog, genes, matrices = load_libraries(args.input)
    result = {f"{a}_to_{b}": evaluate(catalog, genes, matrices, a, b, args.out)
              for a, b in (("dense", "pilot"), ("pilot", "dense"))}
    (args.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
