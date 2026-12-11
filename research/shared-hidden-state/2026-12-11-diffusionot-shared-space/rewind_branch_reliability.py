"""Independent sister-well repeatability of a measured two-action response."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
SINGLE = {"control_A": 39531199, "control_B": 39531202, "LSD1i_A": 39531211, "LSD1i_B": 39531214}
COMBINED = 39531103
META = 42432717
AUTHOR = ("https://raw.githubusercontent.com/arjunrajlaboratory/iPSC_Rewind/62d9616/"
          "plotScripts/boosterColonyAnalysis/20220824_comparingBarcodeOverlapAcrossSplits.R")


def fetch(fid):
    url = f"https://ndownloader.figshare.com/files/{fid}"
    for tries in range(3):
        try:
            response = requests.get(url, timeout=(10, 80))
            response.raise_for_status()
            data = response.content
            return data, {"id": fid, "bytes": len(data), "sha256": sha256(data).hexdigest()}
        except requests.RequestException:
            if tries == 2:
                raise


def read():
    ids = [META, *SINGLE.values(), COMBINED]
    with ThreadPoolExecutor(max_workers=6) as p:
        content = dict(zip(ids, p.map(fetch, ids)))
    meta = pd.read_excel(io.BytesIO(content[META][0]))
    experiments = meta[meta.experiment == "continuousCulture"]
    timing = (experiments[["library name", "library description", "processed file"]]
              .drop_duplicates(subset=["library name"]).to_dict("records"))
    assert len(timing) == 24
    design = meta[meta.experiment.str.startswith("barcodeBoosters") &
                  meta["library name"].str.contains("TM14|TM28", na=False)]
    design = design[~design["library name"].str.contains("DOT1", na=False)]
    assert len(design) == 12 and sorted(design["library description"].str.extract(r"rep (\d)")[0].value_counts()) == [4]*3
    plates = {"TM14": {}}
    for name, fid in SINGLE.items():
        csv = pd.read_csv(io.BytesIO(content[fid][0]), sep="\t", header=None, names=["barcode", "umi"])
        assert not csv.barcode.duplicated().any()
        plates["TM14"][name] = csv.set_index("barcode").umi
    table = pd.read_csv(io.BytesIO(content[COMBINED][0]), sep="\t",
                        usecols=["BC50StarcodeD8", "UMI", "SampleName"])
    author = requests.get(AUTHOR, timeout=30)
    author.raise_for_status()
    spike = {part[:50] for part in re.findall(r"spikeBC[12] <- '([ACGT]+)'", author.text)}
    assert len(spike) == 2
    artificial = table.BC50StarcodeD8.isin(spike)
    excluded = table.loc[artificial].groupby("SampleName").UMI.sum().to_dict()
    table = table.loc[~artificial]
    combined = table.groupby(["SampleName", "BC50StarcodeD8"]).UMI.sum()
    for rep in (2, 3):
        plates[f"TM28_{rep}"] = {}
        for condition, prefix in (("control", "DMSO"), ("LSD1i", "LSD1i")):
            for split in ("A", "B"):
                plates[f"TM28_{rep}"][f"{condition}_{split}"] = combined.loc[f"TM28_{prefix}_{rep}{split}"]
    files = {fid: note for fid, (_, note) in content.items()}
    files["author_code"] = {"url": AUTHOR, "sha256": sha256(author.content).hexdigest(),
                            "spike_umis_removed": excluded}
    return plates, timing, design[["library name", "library description", "processed file"]].to_dict("records"), files


def arrays(plates, threshold):
    outputs = {}
    for name, data in plates.items():
        rpm = pd.DataFrame({key: 1e6 * v / v.sum() for key, v in data.items()}).fillna(0)
        outcomes = {}
        for src, dst in (("A", "B"), ("B", "A")):
            source = rpm[[f"control_{src}", f"LSD1i_{src}"]].to_numpy()
            future = rpm[[f"control_{dst}", f"LSD1i_{dst}"]].to_numpy()
            # Define the scored cohort using only the source terminal pair.
            retain = source.max(1) >= threshold
            a, b = np.log1p(source[retain]), np.log1p(future[retain])
            outcomes[src] = (a.mean(1), a[:, 1] - a[:, 0], b[:, 1] - b[:, 0])
        outputs[name] = outcomes
    return outputs


def fit_predict(data, target, observed):
    # Equal weight for each independent culture; wells A/B are opposite queries,
    # both nested within that culture for summaries and comparisons.
    x, y, w = [], [], []
    for pair in data:
        for abundance, branch, outcome in pair.values():
            inputs = np.c_[abundance, branch] if observed else abundance[:, None]
            x.append(inputs)
            y.append(outcome)
            w.append(np.full(len(outcome), 1 / (len(data) * len(pair) * len(outcome))))
    x, y, w = map(np.concatenate, (x, y, w))
    xm, ym = w @ x, w @ y
    sd = np.maximum(np.sqrt(w @ (x - xm) ** 2), 1e-8)
    xc = (x - xm) / sd
    coeff = np.linalg.solve(xc.T @ (w[:, None] * xc) + .1 * np.eye(xc.shape[1]), xc.T @ (w * (y - ym)))
    a, b, _ = target
    query = np.c_[a, b] if observed else a[:, None]
    return ym + ((query - xm) / sd) @ coeff


def centered_mse(error):
    return float(np.mean((error - error.mean()) ** 2))


def scores(data):
    rng = np.random.default_rng(71922)
    by_culture = {}
    for held, readouts in data.items():
        train = [v for name, v in data.items() if name != held]
        summary = {}
        for source, target in readouts.items():
            abundance, delta, y = target
            actual = fit_predict(train, target, True)
            weak = fit_predict(train, target, False)
            shuffled = delta.copy()
            for level in np.unique(np.floor(abundance)):
                bucket = np.flatnonzero(np.floor(abundance) == level)
                shuffled[bucket] = rng.permutation(delta[bucket])
            swapped = fit_predict(train, (abundance, shuffled, y), True)
            summary[source] = {
                "eligible": len(y), "raw_contrast_correlation": float(np.corrcoef(delta, y)[0, 1]),
                "mse": {k: float(np.mean((p - y) ** 2)) for k, p in
                        (("zero", np.zeros_like(y)), ("abundance_only", weak), ("transfer", actual),
                         ("swapped_transfer", swapped))},
                "centered": {k: centered_mse(p - y) for k, p in
                             (("zero", np.zeros_like(y)), ("abundance_only", weak), ("transfer", actual),
                              ("swapped_transfer", swapped))},
            }
        by_culture[held] = summary
    mean = {m: {k: float(np.sqrt(np.mean([r[m][k] for v in by_culture.values() for r in v.values()])))
                for k in ("zero", "abundance_only", "transfer", "swapped_transfer")}
            for m in ("mse", "centered")}
    return {"cultures": by_culture, "equal_culture_rmse": mean}


if __name__ == "__main__":
    plate, timecourse, design, source = read()
    experiments = {threshold: scores(arrays(plate, threshold)) for threshold in (30, 200, 500)}
    result = {"source": source, "terminal_sister_well_design": design,
              "separate_continuous_culture_design": timecourse, "result_by_source_rpm": experiments}
    (HERE / "rewind_branch_reliability.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf8")
    print(json.dumps({rpm: r["equal_culture_rmse"] for rpm, r in experiments.items()}, indent=2))
