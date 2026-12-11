"""Forensic replay of the 2025 archived reversed fitting direction, CPU only."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from kaggle import KagglePanel
from paper_panel import ARCHIVE, PaperPanel


def blob(path, digest):
    b = Path(path).read_bytes()
    assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() == digest
    return list(csv.DictReader(b.decode().splitlines()))


def run(panel, name, seeds, published):
    rows = []
    for seed in seeds:
        pred, endpoints, origins = [], [], []
        for held, drug in panel.labels:
            controls, treated = [], []
            for context in dict.fromkeys(panel.cell[(panel.action == drug) | (panel.action == "control")]):
                if context == held:
                    continue
                ctl = np.flatnonzero((panel.cell == context)&(panel.action == "control"))
                trt = np.flatnonzero((panel.cell == context)&(panel.action == drug))
                n = min(len(ctl),len(trt))
                if n:
                    controls.append(panel.expression[ctl[:n]])
                    treated.append(panel.expression[trt[:n]])
            control, treatment = np.concatenate(controls), np.concatenate(treated)
            # This reverses the regression only during fitting, matching commit 3752cf0.
            pc = PCA(n_components=min(100,len(treatment)),random_state=seed)
            reg = Ridge(random_state=42).fit(pc.fit_transform(treatment), control)
            use = (panel.cell == held)&(panel.action == "control")
            truth = (panel.cell == held)&(panel.action == drug)
            tgt = panel.expression[truth].mean(axis=0,dtype=np.float64)
            origin = panel.expression[use].mean(axis=0,dtype=np.float64)
            p = reg.predict(pc.transform(panel.expression[use])).mean(axis=0,dtype=np.float64)
            pred.append(p)
            endpoints.append(tgt)
            origins.append(origin)
            mse = float(np.mean((p-tgt)**2))
            pcc = float(np.corrcoef(p-origin, tgt-origin)[0,1])
            pub = published[name, held, drug]
            rows.append({"seed":seed,"held":held,"drug":drug,"mse":mse,"pcc":pcc,
                         "paper_mse":pub["mse"],"paper_pcc":pub["pcc"]})
        np.savez_compressed(f"historical-{name}-{seed}.npz",labels=panel.labels,pred=pred,truth=endpoints,origin=origins)
    return rows


if __name__ == "__main__":
    distance = blob("published-distance5000.csv","e73b0723797d0c39cf603f22153202488b6bf1c9")
    signed = blob(ARCHIVE/"official/published.tsv","4e0ee77d1c9de758ad83f368a0269db13decd4d5")
    signed_map = {(r["DataSet"],r["op"]):float(r["cor"]) for r in signed if r["method"].lower()=="basereg"}
    pub = {}
    for row in distance:
        if row["metric"]=="mse" and row["method"].lower()=="basereg":
            dataset,held,drug = row["DataSet"],row["outSample"],row["perturb"]
            pub[dataset,held,drug] = {"mse":float(row["performance"]), "pcc":signed_map[dataset,drug+"_"+held]}
    results={}
    for name, panel in (("KaggleCrossCell",KagglePanel(Path("."),ARCHIVE.parent/"fusion/schema.npz",Path("verified-symbols.npz"))),("sciplex3",PaperPanel())):
        rows = run(panel,name,[42,1],pub)
        means = {}
        for seed in [42,1]:
            sub=[r for r in rows if r["seed"]==seed]
            means[str(seed)] = {key:float(np.mean([r[key] for r in sub])) for key in ("mse","pcc","paper_mse","paper_pcc")}
            for m in ["pcc","mse"]:
                x = np.array([r[m] for r in sub])
                y = np.array([r["paper_"+m] for r in sub])
                means[str(seed)][m+"_pearson_across_queries"] = float(np.corrcoef(x,y)[0,1])
                means[str(seed)][m+"_mae_vs_paper"] = float(np.mean(abs(x-y)))
        results[name] = {"summary":means,"rows":rows}
        Path("historical-ridge.json").write_text(json.dumps(results,indent=2))
        print(name,means,flush=True)
