"""Certify action-interaction rank over observed technical-well ranges."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from rectangles import PREFIXES, SUFFIXES, read_assay


SIGNS = np.array([1, -1, -1, 1])


def observable(end, scale):
    table = np.empty((len(PREFIXES), len(SUFFIXES), 3))
    for i, p in enumerate(PREFIXES):
        for j, s in enumerate(SUFFIXES):
            values, vehicle = end[p + s]
            low = np.nanmin(values, axis=1)
            high = np.nanmax(values, axis=1)
            center = np.nanmean(values, axis=1)
            if scale == "log_positive":
                if np.any(low <= 0):
                    table[i, j] = np.nan
                    continue
                low, high, center = np.log(low), np.log(high), np.log(center)
            else:
                denominator = 1e4 if scale == "raw_per_10000" else vehicle
                low, high, center = [q / denominator for q in (low, high, center)]
            table[i, j] = np.minimum(SIGNS * low, SIGNS * high).sum(), center @ SIGNS, np.maximum(
                SIGNS * low, SIGNS * high).sum()
    return table


def corner_certificate(table, dimension, columns, rows=range(len(PREFIXES))):
    vertices = np.array(list(product((0, 2), repeat=dimension ** 2)))
    positions = np.arange(dimension ** 2)
    certified = []
    tested = 0
    for i, j in product(combinations(rows, dimension), combinations(columns, dimension)):
        intervals = table[np.ix_(i, j)].reshape(-1, 3)
        if not np.isfinite(intervals).all():
            continue
        tested += 1
        values = np.linalg.det(intervals[positions, vertices].reshape(-1, dimension, dimension))
        lower, upper = values.min(), values.max()
        separation = max(lower, -upper)
        if separation > 1e-12:
            max_frobenius2 = np.sum(np.maximum(abs(intervals[:, 0]), abs(intervals[:, 2])) ** 2)
            singular_lower = separation / (max_frobenius2 / (dimension - 1)) ** ((dimension - 1) / 2)
            certified.append({"prefixes": [PREFIXES[k] for k in i], "suffixes": [SUFFIXES[k] for k in j],
                              "determinant": [float(lower), float(upper)],
                              "minimum_singular_value_bound": float(singular_lower)})
    ranked = sorted(certified, key=lambda w: w["minimum_singular_value_bound"], reverse=True)
    return {"tested": tested, "certified": len(certified), "strongest": ranked[:3]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    _, end = read_assay(args.workbook)
    result = {}
    for scale in ("raw_per_10000", "vehicle_normalized", "log_positive"):
        table = observable(end, scale)
        subsets = {"all": tuple(range(len(SUFFIXES))),
                   "after_final_recovery": tuple(i for i, p in enumerate(SUFFIXES) if p[1] > 0),
                   "immediate": tuple(i for i, p in enumerate(SUFFIXES) if p[1] == 0)}
        result[scale] = {
            "finite_cells": int(np.sum(np.isfinite(table[:, :, 1]))),
            "subsets": {name: {str(k): corner_certificate(table, k, cols) for k in (2, 3)}
                        for name, cols in subsets.items()},
        }
        result[scale]["fixed_clock"] = {
            "first_dose_duration": {str(v): corner_certificate(
                table, 3, subsets["all"], [i for i, p in enumerate(PREFIXES) if p[0] == v])
                for v in (1, 2, 3)},
            "first_recovery_duration": {str(v): corner_certificate(
                table, 3, subsets["all"], [i for i, p in enumerate(PREFIXES) if p[1] == v])
                for v in (2, 5, 10)},
            "second_dose_duration": {str(v): corner_certificate(
                table, 3, [i for i, p in enumerate(SUFFIXES) if p[0] == v])
                for v in (1, 2, 3)},
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
