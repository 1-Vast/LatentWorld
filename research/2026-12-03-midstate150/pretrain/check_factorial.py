"""Re-score the two single-supervision ablations from saved outputs and factual RNA."""
import json
from pathlib import Path
import sys

import numpy as np


def check(folder, bench, data):
    sys.path.insert(0, str(bench))
    from kaggle import KagglePanel
    from paper_panel import PaperPanel
    report = json.loads((folder/"ablation.json").read_text())
    panels = {"sciplex":PaperPanel(), "kaggle":KagglePanel(bench,data/"schema.npz",bench/"verified-symbols.npz")}
    differences = []
    conditions = 0
    for name, panel in panels.items():
        for arm in ("atac_only","phase_only"):
            saved = np.load(folder/name/(arm+"-natural.npz"))
            np.testing.assert_array_equal(saved["labels"],panel.labels)
            cor, mse = [], []
            for (cell,drug),pred in zip(saved["labels"],saved["pred"]):
                src = panel.expression[(panel.cell==cell)&(panel.action=="control")].mean(0,dtype=float)
                measured = panel.expression[(panel.cell==cell)&(panel.action==drug)].mean(0,dtype=float)
                cor.append(np.corrcoef(pred-src,measured-src)[0,1])
                mse.append(np.mean((pred-measured)**2))
            view = report["drug"][arm+"/"+name]["overall"]
            differences.extend([abs(view["pcc_delta"]-np.mean(cor)),abs(view["mse"]-np.mean(mse))])
            conditions += len(mse)
    assert max(differences)<1e-8
    out = {"condition_outputs_rescored":conditions, "max_summary_difference":float(max(differences))}
    (folder/"verification.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    check(*(Path(v) for v in sys.argv[1:]))
