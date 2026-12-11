"""Build paired live-cell trajectories for the latent-flow comparison on the server."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(legacy, books, out):
    sys.path.insert(0, str(legacy.resolve()))
    from prepare import read_selected, workbook_rows

    receipt = json.loads((books / "source.json").read_text())
    for key in ("tx", "erk"):
        path = books / f"df_{key}_MCF10A.xlsx"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["workbooks"][key]
    labels = {"Imaging Media": (0., "natural", 149)}
    for d in ("1", "3.164", "10"):
        for suffix, arm, cut in [("", "continue", 149), ("PD 4 h before fix100nM", "inhibit", 149),
                                 ("PD 1h before fix100nM", "inhibit", 179)]:
            labels[f"EGF{d}ng/ml" + suffix] = (float(d), arm, cut)
    tx = workbook_rows(books / "df_tx_MCF10A.xlsx")
    _, header = next(tx)
    rows = []
    for number, values in tx:
        treatment, well, plate = [values[c] for c in header]
        if treatment in labels:
            rows.append((number, plate, well, *labels[treatment]))
    index = np.array([r[0] for r in rows])
    plate, well, dose, arm, cut = np.asarray([r[1:] for r in rows]).T
    dose, cut = dose.astype(float), cut.astype(int)
    y, names = read_selected(books / "df_erk_MCF10A.xlsx", index, 190)
    assert names == [f"df_erk{t}" for t in range(1,191)]
    reference = (arm == "natural") & np.isin(well, ["10", "15"])
    W = 1 / (1+y)
    calibration = {}
    for day in np.unique(plate):
        selected = (plate == day) & reference
        assert set(well[selected]) == {"10", "15"}
        q1, med, q3 = np.nanpercentile(W[selected, :28], [25,50,75])
        assert q3 > q1
        W[plate == day] = (med - W[plate == day])/(q3-q1)
        calibration[day] = dict(n=int(selected.sum()), median=med, iqr=q3-q1)
    keep = ~reference & np.isfinite(W[:, 34:189]).all(axis=1)
    counts = []
    for day in np.unique(plate):
        for d, a, t in labels.values():
            m = (plate==day) & (dose==d) & (arm==a) & (cut==t) & ~reference
            counts.append(dict(day=day,dose=d,arm=a,cut=t,source=int(m.sum()),
                               cells=int((m & keep).sum()),wells=len(set(well[m & keep]))))
            assert (m & keep).any(), (day,d,a,t)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"panel.npz", y=W[keep], date=plate[keep], plate=plate[keep],
                        well=well[keep], arm=arm[keep], dose=dose[keep], cut=cut[keep], source_row=index[keep])
    result = dict(source=receipt["source"], md5=receipt["md5"], processed_cells=int(keep.sum()),
                  calibration=calibration, reference_wells=["10","15"], early_frames=[0,27],
                  required_frames=[34,188], labels=labels, by_condition=counts,
                  panel_sha256=hashlib.sha256((out/"panel.npz").read_bytes()).hexdigest())
    (out/"source.json").write_text(json.dumps(result,indent=2) + "\n")
    print("Eligible trajectories:", int(keep.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "books", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    main(args.legacy, args.books, args.out)
