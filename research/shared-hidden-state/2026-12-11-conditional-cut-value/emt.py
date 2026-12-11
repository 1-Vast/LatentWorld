"""Replay true continue and withdrawal trajectories from one fixed RNA cut."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar


COUNTS = "GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz"
META = "GSE145850_family.soft.gz"
SHA = {COUNTS: "030f84e3ae72ab23e6ac8308990148c5895d2af2c700249c5351609f46eda09f",
       META: "a8c64d8adac1c27ad038afc5dcd1b8ae76b00d22b2571a3db0b4903adf6d65f6"}
TICKS = np.array([2., 4., 6.])


def read(directory):
    for name, expected in SHA.items():
        assert sha256((directory/name).read_bytes()).hexdigest() == expected
    title = {}
    gsm = None
    with gzip.open(directory/META, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                gsm = line.strip().split(" = ")[1]
            elif line.startswith("!Sample_title = "):
                title[line.strip().split(" = ")[1]] = gsm
    with gzip.open(directory/COUNTS, "rt") as f:
        reader = csv.reader(f, delimiter="\t")
        header, *records = list(reader)
    assert len(title) == len(header)-1 == 31
    assert set(title.values()) == set(header[1:])
    genes = np.array([r[0] for r in records])
    counts = np.asarray([r[1:] for r in records], dtype=float)
    logged = np.log1p(1e6*counts/counts.sum(0)).T
    sample = {label: logged[header.index(sample_id)-1] for label, sample_id in title.items()}
    panels = {}
    for rep in (1, 2):
        panels[rep] = dict(ongoing=np.stack([sample[f"{t}dTGFB_Rep{rep}"] for t in (2, 4, 6, 8, 10)]),
                           short=np.stack([sample[f"4TGFB_{t}dwithdrawn_Rep{rep}"] for t in (2, 4, 6)]),
                           long=np.stack([sample[f"10dTGFB_{t}dwithdrawn_Rep{rep}"] for t in (2, 4, 6)]))
    return panels, genes


def links(panel, mode):
    on = panel["ongoing"]
    sets = [(on[:-1], on[1:])]
    if mode == "observed":
        short = np.vstack((on[1], panel["short"]))
        x_s, y_s = short[:-1], short[1:]
    else:
        x_s, y_s = on[:0], on[:0]
    long = np.vstack((on[-1], panel["long"]))
    sets.append((np.vstack((x_s, long[:-1])), np.vstack((y_s, long[1:]))))
    return sets


def estimate(x, y, rate):
    decay = np.exp(-2*rate)
    equilibrium = (y-decay*x).mean(axis=0)/(1-decay)
    misfit = np.mean((y-decay*x-(1-decay)*equilibrium)**2)
    return equilibrium, misfit


def fit(sets, separate):
    def parameters(blocks):
        def objective(rate):
            return np.mean([estimate(x, y, rate)[1]/(np.mean((x-y)**2)+1e-8)
                            for x, y in blocks]) + 0.05*rate**2
        result = minimize_scalar(objective, bounds=(0.025, 1.5), method="bounded")
        assert result.success
        return result.x

    rates = [parameters([s]) for s in sets] if separate else [parameters(sets)]*2
    return np.asarray(rates), np.stack([estimate(x, y, rate)[0] for (x, y), rate in zip(sets, rates)])


def prediction(state, rates, equilibrium, clock):
    return equilibrium + np.exp(-rates[:, None]*clock)*(state-equilibrium)


def analyze(panels, genes, test, mode):
    source = panels[3-test]
    target = panels[test]
    observed = [source[k] for k in (("ongoing", "short", "long") if mode == "observed" else ("ongoing", "long"))]
    idx = np.argsort(-np.vstack(observed).mean(0), kind="stable")[:2048]
    source = {k: v[:, idx] for k,v in source.items()}
    target = {k: v[:, idx] for k,v in target.items()}
    base = source["ongoing"][0]
    samples = links(source, mode)
    sets = [(x-base, y-base) for x, y in samples]
    x = np.vstack([v[0] for v in sets])
    y = np.vstack([v[1] for v in sets])
    _, _, right = np.linalg.svd(np.vstack((x, y)), full_matrices=False)
    qx, rx = np.linalg.qr(x.T, mode="reduced")
    _, ry = np.linalg.qr(y.T, mode="reduced")
    left, _, _ = np.linalg.svd(rx@ry.T, full_matrices=False)
    bases = {"static": right[:4], "query": (qx@left[:, :4]).T}
    actual = np.stack((target["ongoing"][2:], target["short"]), axis=1)
    route = np.stack((source["ongoing"][2:], source["short"] if mode == "observed" else
                      source["long"] + source["ongoing"][1]-source["ongoing"][-1]), axis=1)
    open_state, cut_state = (target["ongoing"][i]-base for i in (0, 1))
    start_rows = {"open": open_state, "measured": cut_state, "skip": open_state,
                  "source_cut": source["ongoing"][1]-base}
    arrays = dict(genes=genes[idx], actual=actual, cut=target["ongoing"][1], base=base,
                  origin=target["ongoing"][0], reference=route)
    out = {}
    for name, space in (("full", None), *bases.items()):
        projected = sets if space is None else [(x@space.T, y@space.T) for x, y in sets]
        for option in ("fixed", "action"):
            rates, equilibrium = fit(projected, option == "action")
            key = f"{name}_{option}"
            if space is not None:
                arrays[f"{key}_basis"] = space
            arrays[f"{key}_rates"] = rates
            arrays[f"{key}_equilibrium"] = equilibrium
            for origin, state in start_rows.items():
                state = state if space is None else state@space.T
                cut = prediction(state, rates, equilibrium, 2)[0] if origin == "open" else state
                forecast = np.stack([prediction(cut, rates, equilibrium, t) for t in TICKS])
                half = prediction(cut, rates, equilibrium, 1)
                np.testing.assert_allclose(forecast[0], prediction(half, rates, equilibrium, 1),
                                           atol=1e-12, rtol=0)
                arrays[f"{key}_{origin}_latent_cut"] = cut
                out[f"{key}_{origin}"] = base+(forecast if space is None else forecast@space)
    for origin, row in (("open", 0), ("measured", 1)):
        out[f"direct_{origin}"] = route + (target["ongoing"][row]-source["ongoing"][row])
    out["route_only"] = route
    out["no_change"] = np.broadcast_to(target["ongoing"][1], actual.shape)

    report = {}
    for name, forecast in out.items():
        arrays[f"predicted_{name}"] = forecast
        error = forecast - actual
        contrast = error[:, 0]-error[:, 1]
        report[name] = dict(branch=np.sqrt(np.mean(contrast**2, axis=1)).tolist(),
                            factual=np.sqrt(np.mean(error**2, axis=(1, 2))).tolist(),
                            change=np.sqrt(np.mean(np.diff(error, axis=0)**2, axis=(1, 2))).tolist())
    for name in ("full", "static", "query"):
        for mode in ("fixed", "action"):
            key = f"{name}_{mode}"
            change = out[f"{key}_open"] - out[f"{key}_source_cut"]
            report[f"{key}_open"]["source_cut_effect"] = np.sqrt(
                np.mean((change[:, 0]-change[:, 1])**2, axis=1)).tolist()
            rate = arrays[f"{key}_rates"]
            gain = np.exp(-TICKS[:, None]*rate[None, :])
            report[f"{key}_open"]["cut_sensitivity"] = np.abs(gain[:, 0]-gain[:, 1]).tolist()
    return report, arrays


def main(source, out):
    panels, genes = read(source)
    out.mkdir(parents=True, exist_ok=True)
    scores = {}
    for i in (1, 2):
        scores[i] = {}
        for mode in ("observed", "held_short"):
            scores[i][mode], arrays = analyze(panels, genes, i, mode)
            np.savez_compressed(out/f"rep{i}_{mode}.npz", **arrays)
    (out/"scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
