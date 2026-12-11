"""Join public PDX RNA and clone assignments by exact specimen and barcode."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
ROOT = "https://raw.githubusercontent.com/molonc/drug_resistant_material/main/"
CATALOG = "https://api.github.com/repos/molonc/drug_resistant_material/git/trees/main?recursive=1"
PATIENTS = {"SA609": ("Pt4", "v6"), "SA535": ("Pt5", "v7"), "SA1035": ("Pt6", "v6")}
PROGRAMS = ["cycle", "damage", "stress", "epithelial", "mesenchymal"]
Q = (.1, .25, .5, .75, .9)


def fetch(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(10, 150))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise


def git_content(path, tree):
    row = tree[path]
    content = fetch(ROOT + path)
    digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != row["size"] or digest != row["sha"]:
        raise ValueError(f"Git source blob differs from tree manifest for {path}")
    return content, {"size": len(content), "git_blob_sha": digest}


def rna_metadata(patient, tree):
    binary, source = git_content(f"materials/metadata_drug_resistance/{patient}_10x.csv.gz", tree)
    meta = pd.read_csv(io.BytesIO(gzip.decompress(binary)))
    meta = meta.rename(columns={"treatmentSt": "treatment_st"})
    return meta, source


def stats(table):
    x = table[PROGRAMS].to_numpy()
    return {"n": len(x), "mean": x.mean(0).tolist(), "var": x.var(0).tolist(),
            "quantiles": np.quantile(x, Q, axis=0).T.tolist()}


def bag(table):
    result = {"all": stats(table)}
    if len(table) >= 6:
        hashed = table.Barcode.map(lambda barcode: hashlib.sha256(barcode.encode()).digest())
        order = np.argsort(hashed.to_numpy(), kind="stable")
        first, second = np.array_split(order, 2)
        result["update"] = stats(table.iloc[first])
        result["score"] = stats(table.iloc[second])
    return result


def read_sample(task, tree, rscript):
    patient, arm_key, sample = task
    pt, version = PATIENTS[patient]
    matrix_path = f"materials/scRNAseq_files_filtered/{pt}/{sample}.rds"
    clone_path = f"materials/clonealign_results/clonealign/{patient}-{version}/{sample}.csv.gz"
    matrix, matrix_note = git_content(matrix_path, tree)
    clone, clone_note = git_content(clone_path, tree)
    cmd = [rscript, "--vanilla", str(HERE / "pdx_holiday_read.R")]
    job = subprocess.run(cmd, input=matrix, capture_output=True, check=False)
    if job.returncode:
        raise RuntimeError(f"{sample}: {job.stderr.decode(errors='replace')}")
    expression = pd.read_csv(io.BytesIO(job.stdout), sep="\t")
    annotation = pd.read_csv(io.BytesIO(gzip.decompress(clone)))
    assert set(expression["sample"]) == {sample}
    assert {"Barcode", "clone", "id"} <= set(annotation.columns)
    assert set(annotation.id) == {sample} and annotation.Barcode.is_unique
    merged = expression.merge(annotation[["Barcode", "clone"]], on="Barcode", how="left", validate="one_to_one")
    usable = merged[merged.clone.notna() & ~merged.clone.astype(str).str.lower().isin(
        {"unassigned", "unclassified", "none", "unknown", ""})]
    print(patient, arm_key, sample, len(expression), len(usable), flush=True)
    return patient, arm_key, {"sample": sample, "sources": {matrix_path: matrix_note, clone_path: clone_note},
                              "population": bag(merged),
                              "clones": {str(tag): bag(group) for tag, group in usable.groupby("clone")}}


def main():
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required for the author RDS")
    catalog = json.loads(fetch(CATALOG))
    tree = {row["path"]: row for row in catalog["tree"] if row["type"] == "blob"}
    support = json.loads((HERE / "pdx_holiday_scope.json").read_text())
    result = {}
    tasks = []
    for patient, source in support.items():
        metadata, meta_note = rna_metadata(patient, tree)
        panels = {}
        for cut, candidate in source["candidate_four_bag_panels"].items():
            if candidate["contains_rna_qc_exclusion"]:
                continue
            arms = candidate["readouts"]
            schedules = []
            for key in arms:
                sample_id, = source["samples"][key]["ids"]
                schedule, = metadata.loc[metadata.mouse_id == sample_id, "treatment_st"].dropna().unique()
                schedules.append(schedule)
                if (patient, key, sample_id) not in tasks:
                    tasks.append((patient, key, sample_id))
            start, mid, continued, holiday = schedules
            assert mid.startswith(start) and continued == mid + "T" and holiday == mid + "U", schedules
            panels[cut] = {"keys": arms, "treatment_history": schedules}
        result[patient] = {"panels": panels, "rna_metadata": meta_note, "bags": {}}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for patient, key, data in pool.map(lambda task: read_sample(task, tree, rscript), tasks):
            result[patient]["bags"][key] = data
    out = {"author_tree": catalog["sha"], "programs": PROGRAMS, "quantiles": Q, "patients": result}
    (HERE / "pdx_holiday_rna_bags.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
