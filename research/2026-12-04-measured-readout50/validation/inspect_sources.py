"""Check supplementary source units and quantify a same-plate functional reference."""
from pathlib import Path
import hashlib
import json

import numpy as np
import openpyxl


def summarize_rpe():
    sheet = openpyxl.load_workbook("screen.xlsx", read_only=True, data_only=True).active
    rows = sheet.values
    header = list(next(rows))
    clones = ["SS48", "SS6", "SS119", "SS51", "SS111"]
    cols = [header.index(clone + "_ACTIVITY_SCORE") for clone in clones]
    rows = list(rows)
    n_complete = sum(all(isinstance(row[i], (int, float)) for i in cols) for row in rows)
    source = openpyxl.load_workbook("source.xlsx", read_only=True, data_only=True)
    relative = {}
    for sheetname, c1, c2 in [("Figure 3", 20, 21), ("Figure 4", 6, 7), ("SuppFig5", 1, 2)]:
        measurements = [(str(r[0]), r[1]) for r in source[sheetname].iter_rows(
            min_row=3, max_row=150, min_col=c1, max_col=c2, values_only=True)
            if isinstance(r[0], str) and r[0].startswith("MTT")]
        relative[sheetname] = dict(n=len(measurements), reference_is_one=sum(v == 1 for _,v in measurements))
    return dict(rows=len(rows), cols=header, clones=clones, complete=n_complete,
                normalized_followup=relative,
                files={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in ["article.xml", "source.xlsx", "screen.xlsx"]})


def tiescore(scores, actual):
    chosen = np.isclose(scores, scores.max(1, keepdims=True), rtol=0, atol=1e-10)
    return actual.max(1) - (actual * chosen).sum(1) / chosen.sum(1)


def check_replicates():
    with np.load("../head/predictions/CHLA9_low.npz", allow_pickle=True) as f:
        rep, ids, stg = f["rep"], f["ids"], f["stages"]
        row = {int(k): i for i, k in enumerate(f["ix"])}
        swap = np.array([row[int(k)] for k in f["swapped"]])
        assert np.all(ids != ids[swap]) and np.all(stg == stg[swap])
        scores = {}
        for k in range(rep.shape[-1]):
            actual = rep[:, :, k]
            observed = np.delete(rep, k, axis=2).mean(2)
            for name, method in [("own_two_function_wells", observed),
                                 ("swapped_two_function_wells", observed[swap]),
                                 ("common", f["shared"]), ("observed_RNA", f["own"]),
                                 ("origin_direct", f["origin"]), ("same_observed_direct", f["same_observed"])]:
                scores.setdefault(name, []).append(tiescore(method, actual))
    result = {}
    for name, seq in scores.items():
        losses = np.mean(seq, axis=0)
        indiv = {str(g): float(np.mean([np.mean(losses[(ids == g) & (stg == s)])
                 for s in np.unique(stg[ids == g])])) for g in np.unique(ids)}
        result[name] = {"by_lineage": indiv, "regret": float(np.mean(list(indiv.values())))}
    return dict(lineages=len(np.unique(ids)), menus=len(set(zip(ids.tolist(), stg.tolist()))),
                fold_rows=len(ids), wells=rep.shape[-1], methods=result)


if __name__ == "__main__":
    report = {"rpe1": summarize_rpe(), "technical_discovery_vs_confirmation": check_replicates()}
    Path("validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
