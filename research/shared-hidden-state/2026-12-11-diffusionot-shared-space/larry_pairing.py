"""Hold snapshot distributions fixed while perturbing training clone correspondence."""
from hashlib import sha256
import json

import numpy as np

from larry import (HERE, SOURCE_DIR, advance_arm, emp_fate, encode, fate_model, fit_rows, load,
                   moment, predict, q_emp, q_normal, transport)
from larry_expression import extract


REPEATS = 8


def shuffled(rows, rng):
    # fit_rows appends contiguous edge blocks with equal loss weight per clone.
    # The stage is implicit in the source/target arrays, so callers pass edge lengths.
    change = []
    for block in rows:
        order = rng.permutation(len(block))
        permutation = np.empty_like(order)
        permutation[order] = np.roll(order, 1)
        assert len(block) > 1 and np.all(permutation != np.arange(len(block)))
        for i, (x, _, action, interval, weight) in enumerate(block):
            target = block[permutation[i]][1]
            change.append((x, target, action, interval, weight))
    return change


def evaluation(data, encoding):
    eligible = sorted(c for c, phase in data.groups if phase == 0 and (c, 2) in data.groups and (c, 4) in data.groups)
    partitions = np.array_split(sorted(eligible, key=lambda c: sha256(f"larry-v1-{c}".encode()).digest()), 5)
    rng = np.random.default_rng(7706)
    saved = {}
    support = []
    for fold, held in enumerate(partitions):
        visible = (data.codes >= 0) & ~np.isin(data.codes, held)
        allowed = sorted({c for c, _ in data.groups} - set(held.tolist()))
        d2 = data.stages[0][visible[data.stages[0]]]
        x = encode(data, visible, d2, encoding)
        prior = moment(x[d2])[1]
        moments = {key: moment(x[cells], prior) for key, cells in data.groups.items()}
        _, linked = fit_rows(x, data, allowed, moments, prior)
        edges = [(0, 1), (1, 2), (0, 3), (3, 4)]
        lengths = [sum((c, a) in moments and (c, b) in moments for c in allowed) for a, b in edges]
        blocks = np.split(np.arange(len(linked)), np.cumsum(lengths)[:-1])
        edge_rows = [[linked[i] for i in block] for block in blocks]
        assert [len(block) for block in edge_rows] == lengths
        terminal = np.concatenate([data.stages[j][visible[data.stages[j]]] for j in (2, 4)])
        assert visible[np.r_[d2, terminal]].all()
        read = fate_model(x[terminal], data.names[terminal])
        relinked = [shuffled(edge_rows, rng) for _ in range(REPEATS)]
        variants = {"paired": linked, **{f"shuffle_{i}": row for i, row in enumerate(relinked)}}
        estimates = {(pairing, diff): transport(training, diff)
                     for pairing, training in variants.items() for diff in (False, True)}
        support.append({"fold": fold, "held": len(held), "train_edges": lengths})
        for c in held:
            source = moments[c, 0]
            mid_support = all(len(data.groups.get((c, i), ())) >= 2 for i in (1, 3))
            for arm in range(2):
                cut, end = 1 + 2 * arm, 2 + 2 * arm
                actual = data.groups[c, end]
                truth = emp_fate(data, actual)
                q_end = q_emp(x[actual])
                midpoint = data.groups.get((c, cut))
                q_mid = q_emp(x[midpoint]) if midpoint is not None else None
                for (pairing, diff), fit in estimates.items():
                    mid, future = predict(fit, source, arm)
                    fate = read(future) - truth
                    open_change = (q_normal(future) - q_normal(mid)) - (q_end - q_mid) if q_mid is not None else None
                    observed = []
                    if mid_support:
                        for side in (0, 1):
                            observed_cut, checkpoint = x[midpoint[side::2]], x[midpoint[1-side::2]]
                            update = advance_arm(moment(observed_cut, prior), fit, arm)
                            independent_change = q_end - q_emp(checkpoint)
                            observed.append((read(update) - truth,
                                             (q_normal(update) - q_emp(observed_cut)) - independent_change,
                                             (q_normal(future) - q_normal(mid)) - independent_change))
                    saved[pairing, diff, int(c), arm] = fate, open_change, observed
    return saved, eligible, support


def results(predictions, clones, pairing, diffusion):
    by_arm = [[predictions[pairing, diffusion, c, a] for a in (0, 1)] for c in clones]
    difference = np.stack([item[1][0] - item[0][0] for item in by_arm])
    changes = [edge[1] for item in by_arm for edge in item if edge[1] is not None]
    split = [item for item in by_arm if item[0][2] and item[1][2]]
    observed_difference = np.stack([[v[1][2][i][0] - v[0][2][i][0] for i in (0, 1)] for v in split])
    observed_change = np.stack([view[1] for item in split for edge in item for view in edge[2]])
    same_subset_open = np.stack([view[2] for item in split for edge in item for view in edge[2]])
    return {"branch_rmse": float(np.sqrt(np.mean(difference ** 2))),
            "centered_rmse": float(np.sqrt(np.mean((difference - difference.mean(0)) ** 2))),
            "change_rmse": float(np.sqrt(np.mean(np.asarray(changes) ** 2))),
            "split_clones": len(split),
            "observed_branch_rmse": float(np.sqrt(np.mean(observed_difference ** 2))),
            "observed_change_rmse": float(np.sqrt(np.mean(observed_change ** 2))),
            "same_subset_open_change_rmse": float(np.sqrt(np.mean(same_subset_open ** 2)))}


def main():
    raw = load()
    manifest = json.loads((SOURCE_DIR / "larry-source.json").read_text())
    raw.coords, genes, digest = extract(raw, manifest)
    payload = {"expression_sha256": digest, "metadata_hashes": raw.digests, "genes": genes, "encodings": {}}
    for encoding in ("pca_d2", "pca_all"):
        out, clones, support = evaluation(raw, encoding)
        scores = {}
        for state, label in ((False, "deterministic"), (True, "diffusion")):
            paired = results(out, clones, "paired", state)
            variants = [results(out, clones, f"shuffle_{i}", state) for i in range(REPEATS)]
            interval = {k: [float(np.min([v[k] for v in variants])),
                            float(np.median([v[k] for v in variants])),
                            float(np.max([v[k] for v in variants]))]
                        for k in paired if k != "split_clones"}
            scores[label] = {"paired": paired, "shuffle_range_min_median_max": interval, "shuffles": variants}
            print(encoding, label, paired, interval, flush=True)
        payload["encodings"][encoding] = {"folds": support, "scores": scores}
    (HERE / "larry_pairing_scores.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf8")


if __name__ == "__main__":
    main()
