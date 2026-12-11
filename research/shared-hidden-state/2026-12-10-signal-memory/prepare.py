"""Build unpaired SMAD4 time courses and terminal IF readouts from Teague et al. Figure 4.

Usage: python prepare.py --raw RAW_ROOT --out PANEL_DIR --cut-hours 20
RAW_ROOT contains the author folders 220609, 220629 and 220812.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat


COMMIT = "a1e30191aec6373194c8609f1a342915e8c8c773"
BASE = f"https://raw.githubusercontent.com/idse/BMPintegral/{COMMIT}/figures/level_duration_integral_thresholds"
FILES = ("allSignalData.mat", "combinedExpressionData.mat", "ControlConditionsIF.mat")
BLOBS = {
    "220609": ("73900e02bea3534fb39b812545bac0bf7fff10b7", "49cad002cc92cdfcbda6f98a8d249c41fdf800ad", "a2fffcabb4d10f3d6ac04d798e0f02d933b82422"),
    "220629": ("0ae73ed19313eab75b315b2f47aade67338a19fc", "b2dd47836567abbe0f5f95915cb97e205a63cf75", "4983bce849cc866007c0aa66aa39434cf03e3170"),
    "220812": ("7267109e051b64a9c656b598260819a9954a2f90", "4c61e9b5c748b66ff3854d05707350ffdf5f3a62", "709aa74c346d9809b1d88b9a8a830e1eba00e9f2"),
}


def check_inputs(raw):
    result = {}
    for date, blobs in BLOBS.items():
        for name, expected in zip(FILES, blobs):
            path = raw / date / name
            length = path.stat().st_size
            sha = hashlib.sha1(f"blob {length}\0".encode())
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(2**20), b""):
                    sha.update(block)
            if sha.hexdigest() != expected:
                raise ValueError(f"Git blob mismatch: {path}")
            result[f"{date}/{name}"] = {"bytes": length, "git_blob": expected}
    return result


def schedules(date, data):
    if date == "220812":
        # MATLAB MCOS string array. The archived v5 MAT stores label text in UTF-16.
        text = data["__function_workspace__"].tobytes().decode("utf-16-le", errors="ignore")
        labels = re.findall(r"LDN\d+,\d+(?:\.\d+)?hr", text)
    else:
        labels = [str(s.item()) for s in data["conditions"].ravel()]
    doses = [0, 1, 5, 10, 25, 50, 250, 1000]
    if date == "220609":
        expected = [f"LDN{d}" for d in doses]
    elif date == "220629":
        expected = [f"LDN{d} {h}hr" for h in (42, 32) for d in doses]
    else:
        expected = [f"LDN{d},{h}hr" for d in (0, 10) for h in (0, 20, 22.5, 25, 27.5, 30, 32.5, 35, 42)]
    if labels != expected:
        raise ValueError(f"{date}: condition labels do not match source mapping: {labels}")
    for label in labels:
        dose, *duration = re.findall(r"\d+(?:\.\d+)?", label)
        yield label, int(dose), float(duration[0]) if duration else 42.0


def describe(x):
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0, np.nan, np.nan, np.nan, np.nan
    return len(x), x.mean(), *np.quantile(x, [0.25, 0.50, 0.75])


def write_panel(raw, out, cut):
    files = check_inputs(raw)
    stats = ["n", "mean", "q25", "median", "q75"]
    signal_columns = ["date", "condition", "signal_field", "frame", "hours", *stats]
    endpoint_columns = ["date", "condition", "if_field", "n_cells",
                        *[f"{target}_{s}" for target in ("isl1", "nanog") for s in stats]]
    headers = {
        "conditions.tsv": ["date", "condition", "author_label", "initial_ldn_nm", "bmp_duration_hours",
                           "terminal_hours", "suffix_at_cut", "use_in_branch", "note"],
        "signal.tsv.gz": signal_columns,
        "prefix.tsv.gz": signal_columns,
        "endpoint.tsv.gz": endpoint_columns,
        "endpoint_cells.tsv.gz": ["date", "condition", "if_field", "local_cell", "isl1", "nanog"],
    }
    manifest = {"reference": "10.1038/s41467-024-45719-9", "source_url": BASE, "commit": COMMIT,
                "files": files, "cut_hours": cut, "dates": {},
                "units": {"signal": "Unnormalized archived GFP::SMAD4 nuclear:cytoplasmic readings, fieldwise per frame.",
                          "endpoint": "42 h IF channel 2 ISL1 and channel 4 NANOG, unnormalized intensity.",
                          "identity": "Join only on date and condition. Signal fields, IF fields and cells are nested observations. Separate public well IDs were not supplied.",
                          "prefix": "Contains only frames strictly before the cut in eligible arms whose first shutdown is at or after the cut. Suffixes can include a later planned shutdown.",
                          "unbranched": "220609 continuous-dose reference. 220629 has 32/42 h, 220812 has its own duration grid. Field counts do not count biological replicates.",
                          "controls": "ControlConditionsIF.mat is fingerprinted but is not used for normalization or thresholding. No future frames or IF labels calibrate prefix inputs."}}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp, ExitStack() as stack:
        stage = Path(tmp)
        writers = {}
        for name, columns in headers.items():
            path = stage / name
            handle = gzip.open(path, "wt", encoding="utf-8", newline="") if name.endswith(".gz") else path.open("w", encoding="utf-8", newline="")
            writers[name] = csv.writer(stack.enter_context(handle), delimiter="\t", lineterminator="\n")
            writers[name].writerow(columns)
        for date in BLOBS:
            data = loadmat(raw / date / FILES[1])
            design = list(schedules(date, data))
            m = data["m"]
            sig = loadmat(raw / date / FILES[0], variable_names=["Sall", "tvec"])
            time = sig["tvec"].reshape(-1)
            signal = sig["Sall"]
            expected_condition_counts = {17, 18} if date == "220812" else {len(design)}
            if (signal.ndim != 3 or signal.shape[0] != len(time) or signal.shape[1] not in expected_condition_counts
                    or m.ndim != 2 or m.shape[0] != len(design)):
                raise ValueError(f"{date}: incompatible MAT dimensions {time.shape}, {signal.shape}, {m.shape}")
            if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
                raise ValueError(f"{date}: invalid real observation clock")
            manifest["dates"][date] = {"conditions": len(design), "frames": len(time),
                                       "hours_first_last": [float(time[0]), float(time[-1])],
                                       "step_hours_median": float(np.median(np.diff(time))),
                                       "signal_field_slots": signal.shape[2], "if_field_slots": m.shape[1]}
            for c, (label, dose, duration) in enumerate(design):
                key = (date, c + 1)
                # The authors substituted a different date for this arm in the published plot.
                excluded = date == "220812" and c + 1 == 18
                eligible = not excluded and duration >= cut and duration > 0
                if duration < cut:
                    suffix = "shutdown_before_cut"
                elif duration == cut:
                    suffix = "shutdown_at_cut"
                elif duration < 42:
                    suffix = "continue_then_shutdown"
                else:
                    suffix = "continue_to_endpoint"
                note = "archive arm excluded: authors substituted 220609 LDN10 for plotting" if excluded else ""
                writers["conditions.tsv"].writerow([*key, label, dose, duration, 42, suffix, int(eligible), note])
                if excluded:
                    continue
                for t, hours in enumerate(time):
                    for f in range(signal.shape[2]):
                        row = [*key, f + 1, t + 1, float(hours), *describe(signal[t, c, f])]
                        writers["signal.tsv.gz"].writerow(row)
                        if eligible and hours < cut:
                            writers["prefix.tsv.gz"].writerow(row)
                for f, cells in enumerate(m[c]):
                    if cells.size == 0:
                        continue
                    if cells.ndim != 2 or cells.shape[1] < 4:
                        raise ValueError(f"{date}/{label}/{f+1}: missing IF channels")
                    isl1, nanog = cells[:, 1], cells[:, 3]
                    writers["endpoint.tsv.gz"].writerow([*key, f + 1, len(cells), *describe(isl1), *describe(nanog)])
                    writers["endpoint_cells.tsv.gz"].writerows([*key, f + 1, i + 1, x, y] for i, (x,y) in enumerate(zip(isl1, nanog)))
        stack.close()
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in [*headers, "manifest.json"]:
            (stage / name).replace(out / name)
    print(json.dumps(manifest["dates"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cut-hours", type=float, default=20.0)
    args = p.parse_args()
    if not 0 < args.cut_hours < 42:
        p.error("choose a prefix cut strictly between 0 and 42 hours")
    write_panel(args.raw, args.out, args.cut_hours)
