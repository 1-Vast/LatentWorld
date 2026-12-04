"""Fit on four archived studies, freeze at baseline, then score separate GEO endpoints."""
import argparse
import csv
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from phase import CARRY, GAIN, StudyForecast, fit_predict
from local_control import fit_local_predict, predict as slope_predict
from local_attribution import best_for_kernel, endpoint_only, kernels


ROOT = Path("/root/autodl-tmp")
RELIABILITY = ROOT / "lcw_reliability10_20261203"
TRAIN_SOURCE = RELIABILITY / "source/adipose.npz"
ARRAYS = {"GSE119593": "GPL10558", "GSE37836": "GPL6884"}
RNA = "GSE245619"
QUERIES = (*ARRAYS, RNA + "_filename", RNA + "_gsm")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def array_samples(study):
    data = {}
    characteristics = []
    with gzip.open(study + "_series_matrix.txt.gz", "rt") as stream:
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                key, *values = next(csv.reader([line], delimiter="\t"))
                if key == "!Sample_characteristics_ch1":
                    characteristics.append(values)
                else:
                    data[key] = values
    columns = []
    for j, (gsm, title) in enumerate(zip(data["!Sample_geo_accession"], data["!Sample_title"])):
        info = dict(v[j].split(": ", 1) for v in characteristics)
        if study == "GSE119593":
            if " ".join(info["treatment"].split()) != "0 mM fructose":
                continue
            hour = int(info["time"].split()[0])
        else:
            hour = {"0hr": 0, "1day": 24, "2day": 48}.get(info["time after induction"], -1)
        if hour in (0, 24, 48):
            columns.append((gsm, hour, title))
    return columns


def read_array(study, hour):
    rows = array_samples(study)
    names = [gsm for gsm, h, _ in rows if h == hour]
    source = study + "_series_matrix.txt.gz"
    array = pd.read_csv(source, sep="\t", comment="!", usecols=["ID_REF", *names], index_col="ID_REF")
    annot = ARRAYS[study] + ".annot.gz"
    with gzip.open(annot, "rt") as stream:
        skip = next(i for i, line in enumerate(stream) if line.startswith("ID\t"))
    mapping = pd.read_csv(annot, sep="\t", skiprows=skip, comment="!", dtype=str,
                          usecols=["ID", "Gene symbol"]).dropna().drop_duplicates()
    mapping = mapping[mapping["Gene symbol"].str.fullmatch(r"[A-Za-z0-9_.-]+")]
    mapping = mapping[~mapping.ID.duplicated(keep=False)].set_index("ID")["Gene symbol"]
    return array.groupby(array.index.astype(str).map(mapping)).median()


def read_counts(hour, label):
    token = {0: "d0" if label == "filename" else "6h", 24: "d1", 48: "d2"}[hour]
    paths = sorted(Path(".").glob(f"GSM*_SGBS_v*_{token}-htseq_counts.txt.gz"))
    assert len(paths) == 4, (hour, label, paths)
    meta = pd.read_csv("gene_ids.gz", sep="\t", compression="gzip", usecols=["Symbol", "dbXrefs"])
    meta["ens"] = meta.dbXrefs.str.findall(r"Ensembl:(ENSG\d+)(?=\||$)")
    meta = meta.explode("ens")[["ens", "Symbol"]].dropna().drop_duplicates()
    mapping = meta[~meta.ens.duplicated(False)].set_index("ens").Symbol
    columns = []
    for path in paths:
        counts = pd.read_csv(path, sep="\t", header=None, names=["gene", "count"]).set_index("gene")["count"]
        by_gene = counts.groupby(counts.index.str.split(".").str[0].map(mapping)).sum()
        columns.append(by_gene.rename(path.name.split("_")[0]))
    return pd.concat(columns, axis=1, join="inner")


def measured(label, hour):
    if label in ARRAYS:
        return read_array(label, hour)
    return read_counts(hour, label.rsplit("_", 1)[1])


def rank_mean(frame, genes):
    matrix = frame.loc[genes].to_numpy(dtype=float).T
    assert np.isfinite(matrix).all()
    return ((rankdata(matrix, axis=-1) - 1) / (len(genes) - 1)).mean(axis=0)


def normalized(a):
    return (a - a.mean(-1, keepdims=True)) / np.maximum(a.std(-1, keepdims=True), 1e-10)


def slope_without_midpoint(z, query):
    train, dev = z[:3], z[3]
    n = z.shape[-1]
    best = None
    for name, kernel in (("global", np.ones((n, n)) / n), ("individual", np.eye(n))):
        for penalty in (0.01, 0.25):
            for gain in GAIN:
                for carry in CARRY:
                    pred = slope_predict(train, dev[None, 0], kernel, penalty, carry, gain)
                    err = float(np.sqrt(np.mean((pred[0] - dev[2]) ** 2)))
                    if best is None or err < best[0] - 1e-12:
                        best = (err, slope_predict(train, query, kernel, penalty, carry, gain),
                                dict(kernel=name, penalty=penalty, gain=gain, carry=carry, dev=err))
    return best[1:]


def old_models(x, rep, genes, query):
    """Refit the earlier reliability model under the new platform intersection."""
    archive = ROOT / "lcw_horizon10_20261203/git-export"
    sys.path[:0] = [str(RELIABILITY), str(archive), str(archive / "research/2026-12-02-latent-time10/main"),
                    str(archive / "research/2026-12-03-horizon10")]
    from model import Config as Basis, fit as encode
    from reliability import Config, ROUNDS, fit
    from src.world.physical_time import StageClock
    from transition import Settings, TimeMaps, learn
    from experiment import ridge_candidates, ridge_pred

    xt, train_rep, names = x[:3], rep[:3], np.array(["GSE20697", "GSE80614", "GSE84500"])
    clock = StageClock.fit(xt, np.array([0, 24, 48]), feature_names=list(genes), condition_id="adipose")
    base = encode(xt, names, genes, Basis(rank=15, tail=.85, carry=.86, radius=.7), clock)
    parent = learn(base, xt, names, Settings(shared=.7, balance=.5, nonlinear=True))
    all_x = np.concatenate([x[3:4, 0], query])
    data, params = {}, {}
    for route in ("open", "direct"):
        cfg = Config()
        def evaluate(cfg):
            model = fit(parent, base, xt, train_rep, names, cfg, TimeMaps)[0]
            pred = model.forecast(all_x, route)
            score = np.sqrt(np.mean((pred[0] - x[3, 2]) ** 2))
            return score, pred, model
        best, stored, kept = evaluate(cfg)
        for key, value in ROUNDS:
            alt = replace(cfg, **{key: value})
            if key in ("individual", "pool", "floor") and alt.strength == 0:
                alt = replace(alt, strength=.75)
            score, preds, trained = evaluate(alt)
            if score < best - 1e-12:
                best, stored, cfg, kept = score, preds, alt, trained
        data["previous_" + route] = stored[1:]
        if route == "open":
            probs, states = base.initial_state(query, genes)
            data["mid_previous_open"] = base.readout([kept.step(s, 1) for s in states], probs)
        params["previous_" + route] = asdict(cfg)
    trial = [ridge_pred(base, all_x, mat) for mat in ridge_candidates(base, xt, train_rep, names)["ridge"]]
    ix = int(np.argmin([np.mean((y[0] - x[3, 2]) ** 2) for y in trial]))
    data["full_ridge"] = trial[ix][1:]
    params["full_ridge"] = ix
    return data, params


def freeze(out):
    out.mkdir(parents=True, exist_ok=False)
    baselines = [measured(label, 0) for label in QUERIES]
    source = np.load(TRAIN_SOURCE)
    expected = ["GSE20697", "GSE80614", "GSE84500", "GSE249195"]
    assert source["ids"].tolist() == expected
    common = sorted(set(source["genes"]).intersection(*(frame.index for frame in baselines)))
    assert len(common) >= 64
    index = pd.Index(source["genes"]).get_indexer(common)
    native = source["rep_native"][..., index]
    observed = np.isfinite(native).all(axis=-1)
    assert np.array_equal(observed, np.isfinite(native).any(axis=-1))
    raw = np.full(native.shape, np.nan)
    raw[observed] = (rankdata(native[observed], axis=-1) - 1) / (len(common) - 1)
    x = np.nanmean(raw, axis=2)
    q = np.stack([rank_mean(frame, common) for frame in baselines])
    names = np.array(common)
    eligible = np.where((x[:3].mean((0, 1)) >= np.median(x[:3].mean((0, 1)))) & (x[:3].var((0, 1)) > 1e-10))[0]
    hashes = sorted(eligible, key=lambda i: hashlib.sha256(common[i].encode()).digest())
    temporal = eligible[np.argsort(-x[:3].mean(0).var(0)[eligible], kind="stable")]
    save_json(out / "inputs.json", {"common_genes": common, "roles": expected, "queries": QUERIES,
                                   "origin_ids": [b.columns.tolist() for b in baselines]})
    for panel, ix in (("dynamic", temporal[:64]), ("hash", hashes[:64])):
        v = x[..., ix]
        z = normalized(v)
        zrep = (raw[..., ix] - v.mean(-1)[:, :, None, None]) / v.std(-1)[:, :, None, None]
        query = normalized(q[:, ix])
        preds, params = old_models(z, zrep, names[ix], query)
        tb = StudyForecast(z[:3], z[3:, 0], z[3:, 2], query)
        preds["local_direct"], params["local_direct"] = fit_local_predict(z[:3], z[3:, 0], z[3:, 2], query)
        preds["no_mid_direct"], params["no_mid_direct"] = slope_without_midpoint(z, query)
        for name, reference in (("fixed_curve_kernel", z[:3]), ("fixed_endpoint_kernel", endpoint_only(z[:3]))):
            dev, preds[name], coef = best_for_kernel(z[:3], z[3:, 0], z[3:, 2], query, kernels(reference)[3])
            params[name] = dict(dev=dev, parameters=coef)
        for method in ("selected", "direct_sweep", "shared_stage", "lupts", "carry", "shuffled", "linear_mid"):
            if method in ("linear_mid", "shuffled"):
                y, m, cfg = fit_predict(z[:3], z[3:, 0], z[3:, 2], query, method)
            else:
                y, m, cfg = tb.get(method)
            preds[method], preds["mid_" + method], params[method] = y, m, cfg
        preds["persistence"] = query
        preds["mean48"] = np.repeat(z[:3, 2].mean(0)[None], len(query), axis=0)
        preds["drift"] = query + (z[:3, 2] - z[:3, 0]).mean(0)
        np.savez_compressed(out / (panel + ".npz"), genes=names[ix], **preds)
        save_json(out / (panel + "-config.json"), params)
    save_json(out / "hashes.json", {p.name: digest(p) for p in sorted(out.iterdir())})


def score(out):
    for name, hash_value in json.loads((out / "hashes.json").read_text()).items():
        assert digest(out / name) == hash_value
    meta = json.loads((out / "inputs.json").read_text())
    common = meta["common_genes"]
    results = {}
    for h in (24, 48):
        frames = [measured(k, h) for k in QUERIES]
        observed = np.stack([rank_mean(frame, common) for frame in frames])
        for panel in ("dynamic", "hash"):
            p = np.load(out / (panel + ".npz"))
            y = normalized(observed[:, pd.Index(common).get_indexer(p["genes"])])
            np.save(out / f"{panel}-observed{h}.npy", y)
            results[f"{panel}-{h}"] = {k: np.sqrt(np.mean((p[k] - y) ** 2, axis=1)).tolist() for k in p.files
                                         if k != "genes" and k.startswith("mid_") == (h == 24)}
    save_json(out / "summary.json", {"groups": QUERIES, "common_genes": len(common), "rmse": results})
    paths = [*Path(".").glob("*.gz"), TRAIN_SOURCE, Path("PROTOCOL.md"), Path("SAMPLE-AUDIT.md"),
             Path("external.py"), Path("phase.py")]
    save_json(out / "sources.json", {"files": {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in paths},
                                    "samples": {k: array_samples(k) for k in ARRAYS}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["freeze", "score"])
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    (freeze if args.action == "freeze" else score)(args.output)
