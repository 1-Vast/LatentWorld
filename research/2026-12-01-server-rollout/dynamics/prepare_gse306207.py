"""Repackage the audited public eight-column TPM workbook without changing values."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd


CONDITIONS = ("NC", "IBET726", "IBET726W", "726_Oxa")
TITLES = ("DMSO", "IBET726", "IBET726_w3d", "IBET726_Oxa")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("samples_soft", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = pd.read_excel(args.workbook).set_index("gene")
    columns = np.array([[f"S{number}_A375_{name}" for name in CONDITIONS] for number in (1, 2)])
    assert table.shape == (62710, 8) and table.index.is_unique
    assert set(table.columns) == set(columns.flat)
    text = args.samples_soft.read_text(encoding="utf-8")
    entries = dict(re.findall(r"^!Sample_title = ([^\r\n]+)\r?\n!Sample_geo_accession = ([^\r\n]+)", text, re.M))
    titles = np.array([[f"A375_{name}_{number}" for name in TITLES] for number in (1, 2)])
    assert set(titles.flat) == set(entries) and len(set(entries.values())) == 8
    gsm = np.array([[entries[title] for title in row] for row in titles])
    tpm = np.stack([table[row].to_numpy(dtype=float).T for row in columns])
    assert np.isfinite(tpm).all() and (tpm >= 0).all()
    np.savez_compressed(args.output, tpm=tpm, gene=table.index.to_numpy(dtype=str),
                        column=columns, gsm=gsm, title=titles, workbook_name=args.workbook.name,
                        workbook_sha256=sha256(args.workbook.read_bytes()).hexdigest(),
                        sample_soft_sha256=sha256(args.samples_soft.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
