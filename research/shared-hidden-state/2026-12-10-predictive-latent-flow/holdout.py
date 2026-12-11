"""Read previously unused low-dose wells using the fixed early calibration."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def build(books, calibration, legacy, output, condition):
    sys.path.insert(0, str(legacy.resolve()))
    from prepare import read_selected, workbook_rows

    params = json.loads(calibration.read_text())["calibration"]
    tx = workbook_rows(books/"df_tx_MCF10A.xlsx")
    _, cols = next(tx)
    dose, suffix, cut = (("0.1","PD 2 h before fix100nM",169) if condition == "0.1_17h"
                         else ("0.3164","PD 1h before fix100nM",179))
    prefix = "EGF"+dose+"ng/ml"
    labels = {prefix: "continue", prefix+suffix: "inhibit"}
    rows = []
    for n, fields in tx:
        label, well, plate = [fields[c] for c in cols]
        if label in labels:
            rows.append((n, plate, well, labels[label]))
    ids = np.array([r[0] for r in rows])
    date, well, arm = np.array([r[1:] for r in rows]).T
    y, names = read_selected(books/"df_erk_MCF10A.xlsx",ids,190)
    assert names == [f"df_erk{i}" for i in range(1,191)]
    for day, ref in params.items():
        idx = date == day
        y[idx] = (ref["median"] - 1/(1+y[idx]))/ref["iqr"]
    valid = np.isfinite(y[:,34:189]).all(axis=1)
    assert set(zip(date[valid],arm[valid])) == {(str(d),a) for d in (1,2,3) for a in labels.values()}
    data = dict(y=y, date=date, plate=date, well=well, arm=arm, dose=np.full(len(y),float(dose)),
                cut=np.where(arm=="inhibit",cut,149), source_row=ids)
    np.savez_compressed(output, **{k:v[valid] for k,v in data.items()})
    print("New condition:", int(valid.sum()), "of", len(valid), "aligned cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition",choices=("0.3164_18h","0.1_17h"),default="0.3164_18h")
    for argument in ("books","calibration","legacy","output"):
        parser.add_argument("--"+argument, type=Path, required=True)
    args = parser.parse_args()
    build(args.books, args.calibration, args.legacy, args.output, args.condition)
