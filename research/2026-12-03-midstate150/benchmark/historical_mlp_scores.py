"""Compare the reversed MLP in the original publication release with its archival rows."""
import csv
import json
from pathlib import Path

import numpy as np

from kaggle import KagglePanel
from paper_panel import ARCHIVE, PaperPanel


def compare(panel, files, dataset):
    archive = np.load(files/"baseMLP.npz")
    np.testing.assert_array_equal(archive["labels"],panel.labels)
    with (ARCHIVE/"official/published.tsv").open(newline="") as f:
        pcc = {r["op"]:float(r["cor"]) for r in csv.DictReader(f) if r["method"]=="baseMLP" and r["DataSet"]==dataset}
    with Path("published-distance5000.csv").open(newline="") as f:
        mse = {(r["outSample"],r["perturb"]):float(r["performance"]) for r in csv.DictReader(f)
               if r["method"]=="baseMLP" and r["DataSet"]==dataset and r["metric"]=="mse"}
    scores=[]
    for (cell,drug), pred in zip(panel.labels,archive["pred"]):
        x = panel.expression[(panel.cell==cell)&(panel.action=="control")].mean(0,dtype=np.float64)
        y = panel.expression[(panel.cell==cell)&(panel.action==drug)].mean(0,dtype=np.float64)
        scores.append([np.corrcoef(y-x,pred-x)[0,1],pcc[f"{drug}_{cell}"],np.mean((y-pred)**2),mse[cell,drug]])
    model_c, paper_c, model_e, paper_e = np.asarray(scores).T
    return dict(n=len(scores), rerun_PCC=float(model_c.mean()), paper_PCC=float(paper_c.mean()),
                rerun_MSE=float(model_e.mean()), paper_MSE=float(paper_e.mean()),
                correlation_between_condition_PCCs=float(np.corrcoef(model_c,paper_c)[0,1]),
                correlation_between_condition_MSEs=float(np.corrcoef(model_e,paper_e)[0,1]))


if __name__=="__main__":
    panels={"KaggleCrossCell":(KagglePanel(Path("."),ARCHIVE.parent/"fusion/schema.npz",Path("verified-symbols.npz")),
                               Path("authors-archived-mlp-kaggle")),
            "sciplex3":(PaperPanel(),Path("authors-archived-mlp-sciplex"))}
    out={key:compare(p,d,key) for key,(p,d) in panels.items()}
    Path("historical-mlp.json").write_text(json.dumps(out,indent=2,allow_nan=False))
