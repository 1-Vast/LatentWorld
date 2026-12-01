"""R8 public TPM and estimability audit, with no invented sequence arms."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
path = HERE / "source/GSE306207_A375_Seq_All_Samples_TPM.xlsx"
table = pd.read_excel(path).set_index("gene")
assert table.index.is_unique
raw = table.to_numpy(float)
assert np.isfinite(raw).all() and (raw >= 0).all()
value = np.log1p(raw)
columns = list(table.columns)
def read(rep, condition, transformed=True):
    column = f"S{rep}_A375_{condition}"
    return (value if transformed else raw)[:, columns.index(column)]

design = np.repeat(np.eye(4), 2, axis=0)
# With observed conditions NC, first-stage, withdrawal, sequence,
# a second-action indicator is identical to its first-stage interaction.
candidate = np.array([[1,0,0,0,0], [1,0,1,0,0],
                      [1,1,1,0,0], [1,1,1,1,1]], dtype=float)
contrast = np.array([0,0,-1,1.])
rows = []
differences = []
for source, target in ((1,2),(2,1)):
    train = np.column_stack([read(source, c, False) for c in ("NC","IBET726","IBET726W","726_Oxa")])
    keep = train.max(1) >= 1
    truth = read(target, "726_Oxa")[keep]
    predictors = {
        "measured_72h_restart": read(target, "IBET726")[keep],
        "other_repeat_72h": read(source, "IBET726")[keep],
        "other_repeat_endpoint": read(source, "726_Oxa")[keep],
        "measured_withdrawal_endpoint_extra": read(target, "IBET726W")[keep],
    }
    for arm, prediction in predictors.items():
        rows.append(dict(source_number=source,target_number=target,arm=arm,n_genes=int(keep.sum()),
                         rmse=float(np.sqrt(np.mean((truth-prediction)**2)))))
    delta = (read(target,"726_Oxa")-read(target,"IBET726W"))[keep]
    train_delta = (read(source,"726_Oxa")-read(source,"IBET726W"))[keep]
    differences.append(dict(source_number=source,target_number=target,n_genes=int(keep.sum()),
                           observed_delta_rms=float(np.sqrt(np.mean(delta**2))),
                           other_repeat_delta_rmse=float(np.sqrt(np.mean((delta-train_delta)**2))),
                           delta_correlation=float(np.corrcoef(delta,train_delta)[0,1])))
result = dict(round="R8",source_file=path.name,bytes=path.stat().st_size,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n_genes_total=len(table),
              sample_columns=columns,group_design=design.tolist(),group_rank=int(np.linalg.matrix_rank(design)),
              group_contrast=contrast.tolist(),contrast_row_space_residual=float(np.linalg.norm(
                  contrast-contrast@np.linalg.pinv(design)@design)),
              candidate_columns=["intercept","later_time_indicator","first_action","second_action","interaction"],
              candidate_design=candidate.tolist(),candidate_rank=int(np.linalg.matrix_rank(candidate)),
              second_action_equals_interaction=bool(np.array_equal(candidate[:,3],candidate[:,4])),
              rows=rows,differences=differences,
              macro={arm:float(np.mean([row["rmse"] for row in rows if row["arm"]==arm])) for arm in predictors})
(HERE/"R8.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
print(json.dumps(result,indent=2))
