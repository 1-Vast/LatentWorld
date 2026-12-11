"""Paired path labels on the fixed GSE306207 group expression workbook."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]/"2026-12-01-predictive-state/sequence-audit/source/GSE306207_A375_Seq_All_Samples_TPM.xlsx"


def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert digest == "5ec2d9ded179e501a194376b39110e3ccf01dd6457d26c42b0c8c60f14239e01"
    table = pd.read_excel(SOURCE).set_index("gene")
    assert table.index.is_unique
    conditions = ["NC","IBET726","IBET726W","726_Oxa"]
    rows = []
    for test in (1,2):
        def matrix(rep):
            return table[[f"S{rep}_A375_{c}" for c in conditions]].to_numpy(dtype=float)
        raw = matrix(3-test)
        keep = raw.max(1) >= 1.
        a,b = np.log1p(raw[keep]), np.log1p(matrix(test)[keep])
        mid = b[:,0] + (a[:,1]-a[:,0])
        seq = mid[:,None] + (a[:,2:]-a[:,1:2])
        direct = b[:,0:1] + (a[:,2:]-a[:,0:1])
        np.testing.assert_allclose(seq,direct,rtol=0,atol=1.e-14)
        predictions = dict(open=seq, direct=direct, endpoint_mean=a[:,2:],
                           measured_restart=b[:,1:2]+(a[:,2:]-a[:,1:2]),
                           wrong_second=seq[:,::-1])
        scores = {key:np.sqrt(np.mean((v-b[:,2:])**2,axis=0)).tolist()
                  for key,v in predictions.items()}
        contrast = np.corrcoef(seq[:,1]-seq[:,0],b[:,3]-b[:,2])[0,1]
        rows.append(dict(test=test,n_genes=int(keep.sum()),rmse=scores,
                         contrast_correlation=float(contrast),
                         predicted_middle_rmse=float(np.sqrt(np.mean((mid-b[:,1])**2))),
                         direct_vs_open_max_abs=float(np.max(np.abs(seq-direct)))))
    res = dict(source_sha256=digest,branches=["withdrawal","published_sequence"],folds=rows,
               equal_number_macro={key:np.mean([r["rmse"][key] for r in rows],axis=0).tolist()
                                   for key in rows[0]["rmse"]})
    (HERE/"scores.json").write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(res["equal_number_macro"]))

if __name__ == "__main__":
    main()
