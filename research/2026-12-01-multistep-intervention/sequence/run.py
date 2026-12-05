"""Two frozen retrospective sequence tests on official GSE176222 counts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", choices=("R1", "R2"), required=True)
    args = parser.parse_args()
    frames, files, tables = [], [], []
    for rep in (1, 2):
        path = HERE / f"source/GSE176222_RsubreadFeatureCounts_rep{rep}.txt.gz"
        table = pd.read_csv(path, sep="\t")
        assert not table["ENTREZID"].duplicated().any()
        table = table.set_index("ENTREZID")
        tables.append(table)
        files.append(dict(name=path.name, bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    common = tables[0].index.intersection(tables[1].index).sort_values()
    # The official first-repeat table has 12 missing E7_CPI entries. This
    # condition is outside both registered contrasts, so omit that column.
    tables = [table.drop(columns=[col for col in table if col.startswith("E7_CPI_")]) for table in tables]
    for table in tables:
        table = table.loc[common]
        counts = table.iloc[:, 1:].to_numpy(dtype=float)
        cpm = counts / counts.sum(0) * 1e6
        frames.append((table.index.to_numpy(), table["GENE"].fillna("").to_numpy(),
                       [col.rsplit("_rep", 1)[0] for col in table.columns[1:]], cpm, np.log1p(cpm)))
    assert np.array_equal(frames[0][0], frames[1][0])
    rows = []
    for source, target in ((0, 1), (1, 0)):
        retained = frames[source][3].max(1) >= 1
        def condition(rep, name):
            return frames[rep][4][retained, frames[rep][2].index(name)]
        if args.round == "R1":
            truth = condition(target, "WNT_ACT")-condition(target, "E7_ACT")
            predictions = dict(zero=np.zeros_like(truth),
                early_identity=condition(source, "WNT")-condition(source, "E7"),
                other_repeat_late=condition(source, "WNT_ACT")-condition(source, "E7_ACT"))
            coefficient = None
        else:
            early_train = condition(source, "WNT_CPI")-condition(source, "WNT")
            late_train = condition(source, "WNT_CPI_ACT")-condition(source, "WNT_ACT")
            coefficient = float(early_train @ late_train / (early_train @ early_train))
            # Forecast uses the same target-repeat early state. Only the scalar
            # relation is estimated from the other repeat's paired early/late data.
            early_target = condition(target, "WNT_CPI")-condition(target, "WNT")
            truth = condition(target, "WNT_CPI_ACT")-condition(target, "WNT_ACT")
            predictions = dict(zero=np.zeros_like(truth), early_identity=early_target,
                               frozen_scalar=coefficient*early_target, other_repeat_late=late_train)
        for arm, prediction in predictions.items():
            denominator = np.linalg.norm(truth)*np.linalg.norm(prediction)
            rows.append(dict(source_repeat=source+1, target_repeat=target+1, n_genes=int(retained.sum()),
                arm=arm, rmse=float(np.sqrt(np.mean((truth-prediction)**2))),
                truth_rms=float(np.sqrt(np.mean(truth**2))),
                cosine=float(truth @ prediction/denominator) if denominator else None,
                correlation=float(np.corrcoef(truth, prediction)[0,1]) if np.std(prediction) else None,
                sign_accuracy=float(np.mean(np.sign(truth)==np.sign(prediction))),
                scalar=coefficient))
    result = dict(round=args.round, files=files, rows=rows,
                  macro={arm:float(np.mean([r["rmse"] for r in rows if r["arm"]==arm])) for arm in predictions})
    (HERE / (args.round+".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
