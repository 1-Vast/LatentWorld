"""Add the previously unscored 17-hour inhibitor wells to the same continuation arm."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare import DOSES, read_selected, workbook_rows


def main(path):
    reference = json.loads((path / "source.json").read_text())["reference"]
    table = workbook_rows(path / "df_tx_MCF10A.xlsx")
    _, header = next(table)
    labels = {f"EGF{d}ng/mlPD 2 h before fix100nM": d for d in DOSES}
    rows = []
    for number, values in table:
        label, well, plate = [values[c] for c in header]
        if label in labels:
            rows.append((number, plate, well, labels[label]))
    row_ids = np.array([r[0] for r in rows])
    plate, well, dose = np.array([r[1:] for r in rows]).T
    y, _ = read_selected(path / "df_erk_MCF10A.xlsx", row_ids, 190)
    for day, constants in reference.items():
        use = plate == day
        y[use] = (constants["median"] - 1/(1+y[use]))/constants["iqr"]
    for d in DOSES:
        with np.load(path / f"dose{d}.npz", allow_pickle=False) as parent:
            cont = parent["arm"] == "continue"
            use = dose == d
            assert not len(np.intersect1d(parent["source_row"], row_ids[use]))
            assert set(plate[use]) == {"1", "2", "3"}
            data = dict(y=y[use], source_row=row_ids[use], plate=plate[use], well=well[use],
                        arm=np.full(use.sum(), "inhibit"))
            data = {k: np.concatenate([parent[k][cont], v]) for k, v in data.items()}
            np.savez_compressed(path / f"late{d}.npz", **data)
            print(d, "new late cells", int(use.sum()), "reused continuation cells", int(cont.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    main(parser.parse_args().panel)
