"""Score second-action regret from frozen predictions on measured sister populations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

out=Path("runs/wm_decision")
out.mkdir(exist_ok=True)
utilities={"both":[-.5,0,.5,-.5,0,.5], "axis1":[-1,0,1,0,0,0],
           "axis2":[0,0,0,-1,0,1],"tradeoff":[-.5,0,.5,.5,0,-.5]}
methods=["kernel_0","kernel_16","kernel_16_matched","kernel_16_swap","rawdirect_16",
         "rank2_16","template_16","signed_16","random"]
rows=[]
for path in sorted(Path("runs/wm_field").glob("*/fold_*.npz")):
    with np.load(path,allow_pickle=False) as f:
        pos={g:i for i,g in enumerate(f["test_source"])}
        for key in [k for k in f.files if k.endswith("_test") and "__" in k]:
            ctx=key[:-5]
            a,b=[f["levels"].tolist().index(r.split("to")[1]) for r in ctx.split("__")]
            pair=f[key]
            ids=np.array([pos[g] for g in pair[:,0]],dtype=int)
            if not len(ids): continue
            truth=f[ctx+"_truth"]
            for rot in range(3):
                pre=f"r{rot}_"
                for m in methods:
                    e=f[pre+"end_"+("kernel_0" if m=="random" else m)][ids]
                    for label,w in utilities.items():
                        diff=truth@w
                        score=(e[:,a]-e[:,b])@w
                        choose=np.where(abs(score)<1e-10,.5,score>0)
                        if m=="random": choose[:]=.5
                        loss=np.maximum(diff,0)-choose*diff
                        valid=f["test_K"][ids]>0
                        if m.endswith(("_swap","_matched")):valid=f[pre+"matched_K"][ids]>0
                        for j in np.flatnonzero(valid):
                            rows.append([m,label,f["clone"][ids[j]],ctx,str(path),rot,diff[j],choose[j],loss[j]])
df=pd.DataFrame(rows,columns=["method","utility","clone","context","fold","rotation","actual_difference","choose_left","regret"])
df.to_csv(out/"decisions.csv",index=False)
table=df.groupby(["utility","method","clone","context"]).regret.mean().groupby(level=[0,1,2]).mean()
report={}
for (u,m),v in table.groupby(level=[0,1]):
    report.setdefault(u,{})[m]=dict(regret=v.mean(),clones=len(v))
for u in utilities:
    own=table.loc[u,"kernel_16_matched"]
    swap=table.loc[u,"kernel_16_swap"]
    assert own.index.equals(swap.index)
    report[u]["matched_wins_losses"]=[int((own<swap-1e-10).sum()),int((own>swap+1e-10).sum())]
(out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
