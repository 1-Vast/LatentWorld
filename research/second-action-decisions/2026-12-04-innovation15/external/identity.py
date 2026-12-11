"""Match 0 h and 6 h RNA against the published early-time columns only."""
import gzip
import hashlib
import json
import re
from itertools import permutations
from pathlib import Path
from xml.parsers import expat
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata, spearmanr


def early_columns():
    columns = "ADEFGHIJK"
    rows = {}
    with ZipFile("mmc4.xlsx") as book:
        strings = ["".join(e.itertext()) for e in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        parser = expat.ParserCreate()
        row, values = 0, {}
        active, field, chunks = None, None, []
        kind = None

        def begin(tag, attrs):
            nonlocal row, values, active, kind, field, chunks
            if tag == "row":
                row, values = int(attrs["r"]), {}
            elif tag == "c":
                col = re.sub("[0-9]+$", "", attrs["r"])
                active = col if col in tuple(columns) else None
                kind = attrs.get("t")
            elif tag == "v" and active is not None:
                field, chunks = active, []

        def end(tag):
            nonlocal field, active
            if tag == "v" and field is not None:
                v = "".join(chunks)
                values[field] = strings[int(v)] if kind == "s" else v
                field = None
            elif tag == "c":
                active = None
            elif tag == "row":
                if row == 2:
                    assert values["D"] == "day 0" and values["H"] == "6 hours"
                if row == 3:
                    assert values["A"] == "Ensembl Gene ID"
                    assert [values[c] for c in columns[1:]] == [f"rep {i}" for i in (1, 2, 3, 4)] * 2
                if row > 3 and re.fullmatch(r"ENSG\d+", values.get("A", "")):
                    try:
                        v = np.array([float(values[c]) for c in columns[1:]])
                    except (ValueError, KeyError):
                        return
                    if np.isfinite(v).all():
                        key = values["A"]
                        assert key not in rows
                        rows[key] = v

        parser.StartElementHandler, parser.EndElementHandler = begin, end
        parser.CharacterDataHandler = lambda v: chunks.append(v) if field is not None else None
        with book.open("xl/worksheets/sheet2.xml") as sheet:
            parser.ParseFile(sheet)
    return rows


def htseq(path):
    genes = {}
    with gzip.open(path, "rt") as file:
        for line in file:
            key, count = line.rstrip().split("\t")
            key = key.split(".")[0]
            if re.fullmatch(r"ENSG\d+", key):
                genes[key] = genes.get(key, 0) + int(count)
    return genes


def contrast(reference, actual, selected):
    a, b = reference[selected], actual[selected]
    keep = (a != 0) & (b != 0)
    return {"genes": int(len(a)), "pearson": float(np.corrcoef(a, b)[0, 1]),
            "spearman": float(spearmanr(a, b).statistic),
            "direction_agreement_nonzero": float(np.mean((a[keep] * b[keep]) > 0)),
            "nonzero_genes": int(keep.sum())}


def main():
    versions = ["v1", "v2", "v4", "v5"]
    files = [next(Path(".").glob(f"GSM*_SGBS_{v}_{time}-htseq_counts.txt.gz"))
             for time in ("d0", "6h") for v in versions]
    counts = [htseq(p) for p in files]
    paper = early_columns()
    ids = sorted(set(paper).intersection(*[set(c) for c in counts]))
    assert len(ids) > 2000
    a = np.stack([paper[g] for g in ids])
    x = np.array([[c[g] for c in counts] for g in ids], dtype=float)
    expressed = np.median(x, axis=1) >= 10
    valid = np.min(x, axis=1) > 0
    ratio = x[valid] / np.exp(np.log(x[valid]).mean(1, keepdims=True))
    factors = np.median(ratio, axis=0)
    norm = np.log2(x/factors + 0.5)
    totals = np.array([sum(c.values()) for c in counts], dtype=float)
    cpm = np.log2((x + 0.5) / (totals / 1e6))
    delta = a[:, 4:].mean(1) - a[:, :4].mean(1)
    diff = norm[:, 4:].mean(1) - norm[:, :4].mean(1)
    focus = expressed & (np.abs(delta) >= np.quantile(np.abs(delta[expressed]), .75))
    all_shared = np.ones(len(ids), dtype=bool)
    scopes = {"all_shared": all_shared, "median_raw_count_at_least_10": expressed, "top_quarter_abs_paper_effect": focus}
    check = {k:contrast(delta, diff, v) for k, v in scopes.items()}
    check_gsm = {k:contrast(delta, -diff, v) for k, v in scopes.items()}
    # Remove each gene's common abundance before matching the individual early samples.
    def profiles(z):
        r = z - z.mean(1, keepdims=True)
        return np.apply_along_axis(rankdata, 0, r[expressed])
    sim = np.corrcoef(profiles(a).T, profiles(norm).T)[:8, 8:]
    perms = np.array(list(permutations(range(8))), dtype=int)
    fit = sim[np.arange(8)[None, :], perms].mean(1)
    idx = np.argsort(-fit, kind="stable")
    aligned = (perms[:, :4] < 4).all(1)
    reversed_time = (perms[:, :4] >= 4).all(1)
    result = {
        "source": "https://pmc-oa-opendata.s3.amazonaws.com/PMC11152682.1/mmc4.xlsx",
        "paper_bytes": Path("mmc4.xlsx").stat().st_size,
        "paper_sha256": hashlib.sha256(Path("mmc4.xlsx").read_bytes()).hexdigest(),
        "paper_columns": "Table S1 inside Supplementary Table S4, A and D:K only",
        "files_in_order": [p.name for p in files], "file_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
        "finite_paper_genes": len(paper), "shared_genes": len(ids),
        "gene_id_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "filename_6h_minus_0h": check, "gsm_6h_minus_0h":check_gsm,
        "cpm_sensitivity_filename":contrast(delta,cpm[:,4:].mean(1)-cpm[:,:4].mean(1),expressed),
        "individual_sample_centered_spearman":sim.tolist(),
        "paper_sample_order":["0h-rep"+str(i) for i in range(1,5)]+["6h-rep"+str(i) for i in range(1,5)],
        "unrestricted_assignment":[files[j].name for j in perms[idx[0]]],
        "unrestricted_score":float(fit[idx[0]]), "second_best_unrestricted":float(fit[idx[1]]),
        "filename_constrained_score":float(fit[aligned].max()), "gsm_constrained_score":float(fit[reversed_time].max())}
    Path("identity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(len(ids),check["median_raw_count_at_least_10"],result["unrestricted_assignment"],flush=True)


if __name__ == "__main__":
    main()
