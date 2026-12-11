"""Score history retention at the measured common ON action in week three."""
import json
from pathlib import Path

import numpy as np

from weekly_rollout import source

root=Path("runs/weekly")
expr,genes,_,idx=source(Path("/root/autodl-tmp/lcw_external_rna_memory_20261211/source/weekly.npz"))
lookup={g:i for i,g in enumerate(genes)}
summary={}
for hold in (1,2,3):
    with np.load(root/f"hold{hold}_max3.npz",allow_pickle=False) as f:
        cols=[lookup[g] for g in f["genes"]]
        y=expr[idx[hold,"C3"],cols]-expr[idx[hold,"I3"],cols]
        basis=f["basis"]
        projection=(y@basis)@basis.T
        forecasts={name:f[name][0,2]-f[name][1,2]
                   for name in ("teacher","joint","expanded","direct","template")}
        forecasts["zero"]=np.zeros_like(y)
        forecasts["carry_previous"]=expr[idx[hold,"C2"],cols]-expr[idx[hold,"I2"],cols]
        scores={}
        for name,v in forecasts.items():
            scores[name]={"mse":float(np.mean((v-y)**2)),
                          "cosine":float(v@y/(np.linalg.norm(v)*np.linalg.norm(y))) if np.any(v) else None}
        summary[hold]=dict(methods=scores,protected_energy=float(projection@projection/(y@y)))
macro={name:float(np.sqrt(np.mean([v["methods"][name]["mse"] for v in summary.values()])))
       for name in next(iter(summary.values()))["methods"]}
(root/"same_action.json").write_text(json.dumps(dict(macro_rmse=macro,by_author_number=summary),indent=2)+"\n")
