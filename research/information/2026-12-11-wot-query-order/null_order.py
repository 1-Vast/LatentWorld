"""Direction controls with the amount of change in target cut state matched."""

import argparse
import json
from pathlib import Path

import numpy as np

from fit import SIZE, order_terms, project


PAIRS = np.array([(0, 3), (1, 4), (2, 5), (0, 1), (1, 2), (3, 4), (4, 5)])


def evaluate(path, out):
    with np.load(path) as data:
        operators = data["operators"]
        prefix = data["prefix"]
        source, target = data["source_start"], data["target_start"]
        observed = data["actual"][:, 64:]
        observed = observed[3:] - observed[:3]
        decoder = data["decoder"]
        directions = data["source_direction"]
        baseline = (source @ prefix) @ operators
        maps = np.einsum("i,hjk->ijhk", source, operators).reshape(SIZE ** 2, -1)
        branch = (operators[3:] - operators[:3]) @ decoder[:, 64:]
        base_cut = target @ prefix
        true_cut = data["cached_order"]
        displacement = np.linalg.norm(true_cut - base_cut)
    rng = np.random.default_rng(818)
    raw = []
    matched = []
    distance = []

    def loss(cut):
        return float(np.sqrt(np.mean((cut @ branch - observed) ** 2)))

    for _ in range(63):
        shuffled = directions.copy()
        for row in shuffled:
            supported = np.flatnonzero(row)
            row[supported] = rng.permutation(row[supported])
        proposal = project(prefix, maps, baseline, order_terms(PAIRS, shuffled, decoder), 1)
        cut = target @ proposal
        difference = cut - base_cut
        norm = np.linalg.norm(difference)
        distance.append(norm)
        raw.append(loss(cut))
        if norm >= displacement and norm > 0:
            scaled = base_cut + (displacement / norm) * difference
            assert abs(np.linalg.norm(scaled - base_cut) - displacement) < 1e-12
            matched.append(loss(scaled))
    np.savez_compressed(out / path.name, raw=raw, matched=matched, distance=distance)
    actual = loss(true_cut)
    return {"true": actual, "base": loss(base_cut), "draws": len(raw),
            "draws_at_least_as_good": int(np.sum(np.array(raw) <= actual)),
            "median": float(np.median(raw)),
            "matched_draws": len(matched),
            "matched_at_least_as_good": int(np.sum(np.array(matched) <= actual)),
            "matched_median": float(np.median(matched)) if matched else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    results = {path.stem: evaluate(path, args.output)
               for path in sorted(args.reference.glob("*_to_*.npz"))}
    (args.output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
