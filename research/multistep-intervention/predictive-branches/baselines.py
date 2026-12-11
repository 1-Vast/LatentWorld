"""Clone-disjoint direct and intermediate-supervised LARRY benchmarks."""

import numpy as np


PENALTIES = (0.1, 1.0, 10.0)


def macro_rmse(error):
    return float(np.sqrt(np.mean(error**2, axis=-1)).mean())


def development_score(prediction, truth):
    error = prediction - truth
    centered = error - error.mean(axis=0)
    return 0.5 * (macro_rmse(error) + float(np.sqrt(np.mean(centered**2))))


def ridge(x, y, penalty):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_center, y_center = x.mean(axis=0), y.mean(axis=0)
    z = x - x_center
    regularizer = max(np.sum(z**2) / min(z.shape), 1e-8) * penalty
    if len(x) < x.shape[1]:
        weight = z.T @ np.linalg.solve(z @ z.T + regularizer * np.eye(len(z)), y - y_center)
    else:
        weight = np.linalg.solve(z.T @ z + regularizer * np.eye(z.shape[1]), z.T @ (y - y_center))
    return x_center, y_center, weight


def predict(model, x):
    x_center, y_center, weight = model
    return (x - x_center) @ weight + y_center


def squared_distance(a, b):
    squared = np.sum(a**2, axis=1)[:, None] + np.sum(b**2, axis=1)[None, :] - 2 * (a @ b.T)
    return np.maximum(squared, 0.0)


def direct_kernel(train_x, train_y, query, penalty):
    train_x = np.asarray(train_x, dtype=np.float64)
    distances = squared_distance(train_x, train_x)
    upper = distances[np.triu_indices(len(train_x), 1)]
    bandwidth = max(float(np.median(upper)), 1e-8)
    kernel = np.exp(-distances / bandwidth)
    center = train_y.mean(axis=0)
    coef = np.linalg.solve(kernel + penalty * np.eye(len(train_x)), train_y - center)
    return np.exp(-squared_distance(query, train_x) / bandwidth) @ coef + center


def fit_predict(x, n, train, dev, ev):
    """Return development-selected D6 G-csf minus M-csf predictions for eval rows."""
    paired = (n[:, [0, 3, 4]] > 0).all(axis=1)
    train_pairs, dev_pairs = train & paired, dev & paired
    if not (np.any(train_pairs) and np.any(dev_pairs) and np.all(paired[ev])):
        raise ValueError("Need paired train, development and evaluation rows")
    if np.any(train & dev) or np.any((train | dev) & ev):
        raise ValueError("Train, development and evaluation rows overlap")

    target = x[:, 3] - x[:, 4]
    source, response = x[train_pairs, 0], target[train_pairs]
    dev_truth = target[dev_pairs]
    query = np.concatenate((x[dev_pairs, 0], x[ev, 0])).astype(np.float64)
    mean = np.broadcast_to(response.mean(axis=0), (len(query), x.shape[-1]))
    candidates = {"zero": [np.zeros_like(mean)], "paired_train_mean": [mean]}
    for name in ("paired_direct_ridge", "all_arm_direct_ridge", "direct_rbf_ridge",
                 "independent_two_step_ridge", "direct_mid_supervised"):
        candidates[name] = []

    def edge(left, right, penalty):
        observed = train & (n[:, left] > 0) & (n[:, right] > 0)
        return ridge(x[observed, left], x[observed, right], penalty)

    # Supervise a direct representation with both D4 arms on all available
    # training edges. At inference it sees only D2, with no D4 observation.
    mid_weights = np.concatenate([edge(0, arm, 1.0)[2] for arm in (1, 2)], axis=1)
    basis = np.linalg.svd(mid_weights, full_matrices=False)[0]

    for penalty in PENALTIES:
        candidates["paired_direct_ridge"].append(predict(ridge(source, response, penalty), query))
        candidates["all_arm_direct_ridge"].append(
            predict(edge(0, 3, penalty), query) - predict(edge(0, 4, penalty), query)
        )
        candidates["direct_rbf_ridge"].append(direct_kernel(source, response, query, penalty))
        mids = [predict(edge(0, arm, penalty), query) for arm in (1, 2)]
        candidates["independent_two_step_ridge"].append(
            predict(edge(1, 3, penalty), mids[0]) - predict(edge(2, 4, penalty), mids[1])
        )
        for rank in (4, 8, 16):
            projection = basis[:, :rank]
            candidates["direct_mid_supervised"].append(
                predict(ridge(source @ projection, response, penalty), query @ projection)
            )

    stop = len(dev_truth)

    def score(values):
        return development_score(values[:stop], dev_truth)

    selected = {name: min(options, key=score) for name, options in candidates.items()}
    direct = ("paired_train_mean", "paired_direct_ridge", "all_arm_direct_ridge",
              "direct_rbf_ridge", "direct_mid_supervised")
    selected["direct_selected"] = min((selected[name] for name in direct), key=score)
    return {name: values[stop:].copy() for name, values in selected.items()}
