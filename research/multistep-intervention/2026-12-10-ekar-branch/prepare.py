"""Read the three row-aligned Figshare workbooks on the authorized server."""
import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np


NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
DOSES = ("10", "1")
REFERENCE = "Imaging Media"


def workbook_rows(path):
    with ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in item.iter(NS + "t")) for item in root]
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet, events=("end",)):
                if row.tag != NS + "row":
                    continue
                fields = {}
                for cell in row.findall(NS + "c"):
                    column = cell.get("r").rstrip("0123456789")
                    value = cell.findtext(NS + "v")
                    if cell.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(NS + "t"))
                    fields[column] = value
                yield int(row.get("r")), fields
                row.clear()


def read_selected(path, row_ids, expected_columns):
    rows = workbook_rows(path)
    number, header = next(rows)
    assert number == 1 and len(header) == expected_columns, (path.name, number, len(header))
    cols = list(header)
    result = np.full((len(row_ids), len(cols)), np.nan)
    indices = {int(v): i for i, v in enumerate(row_ids)}
    for number, fields in rows:
        if number in indices:
            result[indices[number]] = [float(fields[c]) if fields.get(c) not in (None, "", "#N/A", "NaN") else np.nan for c in cols]
    assert number == 71460, (path.name, number)
    return result, list(header.values())


def main(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        books = {}
        for key in ("tx", "erk", "ETGs"):
            name = f"df_{key}_MCF10A.xlsx"
            member, = [x for x in source.namelist() if x.endswith("/SupplementaryData1/" + name)]
            books[key] = out / name
            with source.open(member) as src, books[key].open("wb") as dst:
                shutil.copyfileobj(src, dst, length=2**20)
    tx = workbook_rows(books["tx"])
    i, header = next(tx)
    assert i == 1 and list(header.values()) == ["Treatment", "Well of Origin", "Replicate"], header
    retained = []
    labels = {f"EGF{dose}ng/ml" + suffix: (dose, arm)
              for dose in DOSES for suffix, arm in (("", "continue"), ("PD 4 h before fix100nM", "inhibit"))}
    for i, row in tx:
        label, well, plate = [row[k] for k in header]
        if label in labels or label == REFERENCE:
            retained.append((i, plate, well, *labels.get(label, ("0", "reference"))))
    assert i == 71460
    row_ids = np.array([r[0] for r in retained])
    plate, well, dose, arm = np.array([r[1:] for r in retained]).T
    ekar, times = read_selected(books["erk"], row_ids, 190)
    protein, markers = read_selected(books["ETGs"], row_ids, 8)
    assert markers == ["EGR1_nuc", "PERK_nuc", "cJun_nuc", "cMyc_nuc", "pcFos_nuc", "cFos_nuc", "pRB_nuc", "FRA1_nuc"]

    # For a plate, W = A + B * (1-X) where X is the pre-normalization ratio
    # score. Centering and scaling W by a reference recorded before EGF cancels
    # both A and the future-derived plate factor in B. Flip sign for EKAR orientation.
    W = 1.0 / (1.0 + ekar)
    reference_record = {}
    for day in np.unique(plate):
        ref = (plate == day) & (arm == "reference")
        early = W[ref, :28]
        lo, center, hi = np.nanpercentile(early, [25, 50, 75])
        assert hi > lo and ref.any()
        normalized = (center - W[plate == day]) / (hi - lo)
        test = 2.25 * early + 0.74
        q1, med, q3 = np.nanpercentile(test, [25, 50, 75])
        np.testing.assert_allclose((center-early)/(hi-lo), (med-test)/(q3-q1), atol=2e-10)
        W[plate == day] = normalized
        reference_record[day] = dict(cells=int(ref.sum()), wells=np.unique(well[ref]).tolist(),
                                     median=center, iqr=hi-lo)
    for d in DOSES:
        mask = dose == d
        assert set(zip(plate[mask], arm[mask])) == {(p, a) for p in ("1", "2", "3") for a in ("continue", "inhibit")}
        np.savez_compressed(out / f"dose{d}.npz", y=W[mask], plate=plate[mask], well=well[mask],
                            arm=arm[mask], source_row=row_ids[mask], proteins=protein[mask],
                            protein_names=np.asarray(markers))
    result = dict(source="https://doi.org/10.6084/m9.figshare.27047617.v1",
                  archive_bytes=archive.stat().st_size, md5=hashlib.md5(archive.read_bytes()).hexdigest(),
                  cells=71459, labels=labels, reference=reference_record, reference_frames=[0,27],
                  time_columns=[times[0], times[-1]], proteins=markers,
                  selected_rows={d:int((dose==d).sum()) for d in DOSES},
                  workbooks={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in books.items()})
    assert result["md5"] == "563a3480e52b3a4c83b026d9712a7976"
    (out/"source.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Paired cell rows:", result["selected_rows"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.archive, args.out)
