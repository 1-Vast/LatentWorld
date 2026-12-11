"""Score the already frozen middle and a restart against the external GSE309939 measurements."""
from pathlib import Path
import json
import sys

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"dynamics"))
from external import load, mean_profile

m=load(root.parent/"dynamics/external-model.npz")
p=load(root/"GSE309939_prediction.npz")
def actual(hour):
    data=load(root/f"sources/GSE309939_{hour}h_frozen.npz")
    return mean_profile(data,p["genes"],p["background"])
def rmse(a,b):
    return float(np.sqrt(np.mean((a-b)**2)))
middle,end=actual(24),actual(48)
restart=m["ref"][2]+(middle-m["ref"][1])@m["open_second"][0]
values=dict(middle_rmse=dict(open=rmse(p["middle"],middle),
                             mean_stage=rmse(m["ref"][1],middle),
                             common_drift=rmse(p["x0"]+m["ref"][1]-m["ref"][0],middle)),
            endpoint_rmse=dict(open=rmse(p["open"],end),actual_mid_restart=rmse(restart,end)))
(root/"GSE309939_middle.json").write_text(json.dumps(values,indent=2)+"\n")
print(values)
