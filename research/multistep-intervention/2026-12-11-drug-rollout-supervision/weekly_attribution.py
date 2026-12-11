"""Recover actual forecast errors and their fixed RNA readout floor."""
import json
from pathlib import Path

import numpy as np

from weekly_rollout import source, PATHS

root=Path("runs/weekly")
path=Path("/root/autodl-tmp/lcw_external_rna_memory_20261211/source/weekly.npz")
expr,genes,gsm,idx=source(path)
lookup={g:i for i,g in enumerate(genes)}
measures={}
for setting in (3,4):
    result={}
    for hold in (1,2,3):
        with np.load(root/f"hold{hold}_max{setting}.npz",allow_pickle=False) as f:
            ids=[lookup[g] for g in f["genes"]]
            basis=f["basis"]
            np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-12)
            tr_gsm=set(f["train_gsm"])
            assert all(gsm[j] not in tr_gsm for (rep,_),j in idx.items() if rep==hold)
            if setting==3:
                assert all(gsm[j] not in tr_gsm for (_,c),j in idx.items() if c.endswith("4"))
            valid=[r for r,path in enumerate(PATHS) if (hold,path[-1][0]) in idx]
            a3=np.stack([expr[idx[hold,PATHS[r][-2][0]],ids] for r in valid])
            a4=np.stack([expr[idx[hold,PATHS[r][-1][0]],ids] for r in valid])
            for m in ("teacher","joint","expanded","template"):
                u=f[m][valid]
                errors={"change":u[:,-1]-u[:,-2]-(a4-a3)}
                if len(valid)==2: errors["branch"]=u[0,-1]-u[1,-1]-(a4[0]-a4[1])
                for k,e in errors.items():
                    p=(e@basis)@basis.T
                    inside,outside,total=[np.mean(v*v) for v in (p,e-p,e)]
                    np.testing.assert_allclose(total,inside+outside,atol=1e-12)
                    result.setdefault(m,{}).setdefault(k,{})[hold]=[inside,outside,total]
    measures[setting]={m:{k:dict(inside_mse=v[0],outside_mse=v[1],summed_mse=v[2],
                                 outside_fraction=v[1]/v[2],by_author_number=reports)
                          for k,reports in arm.items() for v in [np.mean(list(reports.values()),axis=0)]}
                       for m,arm in result.items()}
summary=json.loads((root/"summary.json").read_text())
for setting,block in measures.items():
    for m,arm in block.items():
        for k,v in arm.items():
            np.testing.assert_allclose(np.sqrt(v["summed_mse"]),summary[str(setting)][m][k]["rmse"],atol=1e-12)
(root/"attribution.json").write_text(json.dumps(measures,indent=2)+"\n")
