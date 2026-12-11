"""Population-level variation across deterministic, without-replacement samples."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare import save
from probe import fit_projection, keyed_seed, load


def covariance(value):
    residual = value - value.mean(0)
    return residual.T @ residual / (len(value) - 1)


def main(manifest, out):
    _, pop, edge, clouds, masks = load(manifest, False)
    train = {r[key] for r in edge if r["role"] == "fit" for key in ("source_id", "target_id")}
    coords, _ = fit_projection(clouds, masks, train, 16, None)
    results = defaultdict(list)
    for pid, x in coords.items():
        if len(x) < 8:
            continue
        full = covariance(x)
        full_norm = np.linalg.norm(full)
        rng = np.random.default_rng(keyed_seed(17, pid, "sampling"))
        for n in (8, 16, 32, 64):
            if len(x) < n:
                continue
            errors = []
            for _ in range(20):
                ids = rng.permutation(len(x))
                sample = x[ids[:n]]
                mean_error = float(np.mean((sample.mean(0) - x.mean(0))**2))
                cov_error = float(np.linalg.norm(covariance(sample) - full) / max(full_norm, 1e-9))
                half = None
                if len(x) >= 2*n:
                    half = float(np.linalg.norm(sample.mean(0) - x[ids[n:2*n]].mean(0)))
                errors.append((mean_error,cov_error,half))
            results[(pop[pid]["study"], pop[pid]["role"], n)].append(errors)
    rows = []
    for (study, role, n), rep in sorted(results.items()):
        errors = [x for attempts in rep for x in attempts]
        halves = [x[2] for x in errors if x[2] is not None]
        rows.append(dict(study=study, role=role, cells_sampled=n, populations=len(rep), draws=20,
                         mean_rmse=float(np.mean([x[0] for x in errors])**.5),
                         median_relative_cov_error=float(np.median([x[1] for x in errors])),
                         median_disjoint_mean_l2=float(np.median(halves)) if halves else None))
    save(out, dict(rows=rows, representation="R1b", references="observed full bag", design="no independent culture repeats"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.manifest, a.out)
