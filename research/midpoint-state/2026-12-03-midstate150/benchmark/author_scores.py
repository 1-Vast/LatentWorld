"""Match signed change correlations and raw expression MSE to source populations."""
import csv
from collections import defaultdict
import ast
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from kaggle import KagglePanel
from paper_panel import ARCHIVE, PaperPanel


def git_blob(path, expected):
    raw = path.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == expected
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(panel, name, distance, signed):
    keys = {(str(c),str(a)) for c,a in panel.labels}
    by_key = {(f"{a}_{c}"): (c,a) for c,a in keys}
    authors = defaultdict(lambda: defaultdict(dict))
    for r in signed:
        if r["DataSet"] == name and r["op"] in by_key:
            authors[r["method"].lower()][by_key[r["op"]]]["pcc"] = float(r["cor"])
    for r in distance:
        key = r["outSample"],r["perturb"]
        if r["DataSet"] == name and key in keys:
            row = authors[r["method"].lower()][key]
            if r["metric"] == "mse":
                row["mse"] = float(r["performance"])
                row["source_cells"] = int(r["Ncontrol"])
                row["end_cells"] = int(r["Nstimulated"])
            if r["metric"] == "pearson_distance":
                value = float(r["performance"])
                assert abs(max(row["pcc"],0)-value) < 1e-6
    expected_diff = []
    for (cell,action), row in authors["basecontrol"].items():
        x = panel.expression[(panel.cell==cell)&(panel.action=="control")]
        y = panel.expression[(panel.cell==cell)&(panel.action==action)]
        assert (row["source_cells"],row["end_cells"]) == (len(x),len(y))
        baseline = np.mean(np.square(x.mean(0,dtype=np.float64)-y.mean(0,dtype=np.float64)))
        expected_diff.append(abs(baseline-row["mse"]))
    assert max(expected_diff) < 5.1e-5
    return dict(measured_queries=len(keys), actual_vehicle_mse_maxdiff_vs_rounded_paper=max(expected_diff),
                matched_methods={m:{metric:float(np.mean([r[metric] for r in data.values()])) for metric in ["mse","pcc"]}
                                 for m,data in authors.items() if set(data)==keys})


def row_pairing(path, panel):
    import anndata as ad
    from anndata._io.specs import read_elem
    src = (ARCHIVE/"official/baseMLP.py").read_text()
    original = next(n for n in ast.parse(src).body if getattr(n,"name",None) == "generatePairedSample")
    env = {"ad":ad}
    exec(compile(ast.Module(body=[original],type_ignores=[]),"<author>", "exec"),env)
    with h5py.File(path) as f:
        obs = read_elem(f["obs"])
    array = np.arange(len(obs),dtype=np.int64)
    ids = ad.AnnData(X=array.reshape(-1,1),obs=obs)
    passed = 0
    n_train = []
    for held, action in panel.labels:
        subset = ids[ids.obs["condition2"].isin(["control", action])]
        first, second = env["generatePairedSample"](subset,held,action)
        actual = [[] for _ in range(2)]
        comparison = (panel.action == action) | (panel.action == "control")
        for line in dict.fromkeys(panel.cell[comparison]):
            if line == held: continue
            controls = np.flatnonzero((panel.cell == line)&(panel.action == "control"))
            treated = np.flatnonzero((panel.cell == line)&(panel.action == action))
            n = min(len(controls), len(treated))
            actual[0].extend(controls[:n])
            actual[1].extend(treated[:n])
        # Seeds and training order can interact when group order differs.
        same_order = (np.array_equal(np.asarray(first.X)[:,0],actual[0])
                      and np.array_equal(np.asarray(second.X)[:,0],actual[1]))
        assert set(zip(first.X[:,0],second.X[:,0])) == set(zip(*actual))
        passed += int(same_order)
        n_train.append(len(actual[0]))
    return dict(same_pairs=len(n_train),same_order=passed,training_counts=n_train)


if __name__ == "__main__":
    dist = git_blob(Path("published-distance5000.csv"),"e73b0723797d0c39cf603f22153202488b6bf1c9")
    table = git_blob(ARCHIVE/"official/published.tsv","4e0ee77d1c9de758ad83f368a0269db13decd4d5")
    p = KagglePanel(Path("."),ARCHIVE.parent/"fusion/schema.npz",Path("verified-symbols.npz"))
    out = {"KaggleCrossCell":verify(p,"KaggleCrossCell",dist,table),
           "sciplex3":verify(PaperPanel(),"sciplex3",dist,table)}
    out["KaggleCrossCell"]["author_training_pairs"] = row_pairing(Path("KaggleCrossCell.h5ad"),p)
    out["sciplex3"]["author_training_pairs"] = row_pairing(ARCHIVE/"official/sciplex.h5ad",PaperPanel())
    assert all(v["author_training_pairs"]["same_order"] == v["measured_queries"] for v in out.values())
    Path("author-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False))
