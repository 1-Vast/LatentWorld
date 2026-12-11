"""Build the Expt10 24 h group means and external drug-sensitivity labels."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
import warnings
from zipfile import ZipFile

import numpy as np
import openpyxl
import pandas as pd
import rdata
from scipy.io import mmread


# Fixed before screening. The same release gene symbols are used for all nine samples.
GENES = """
ACTB ACTG1 GAPDH RPLP0 RPS18 B2M HPRT1 PPIA
MKI67 TOP2A PCNA MCM2 MCM3 MCM5 CDK1 CCNB1
CCNA2 CDC20 TK1 TYMS CENPF UBE2C RRM2 STMN1
FOS JUN JUNB EGR1 DUSP1 DUSP6 ATF3 IER2
HSPA1A HSP90AA1 HSPA5 DDIT3 HMOX1 NQO1 GADD45A CDKN1A
TP53 BAX BCL2L1 MCL1 MYC CCND1 EGFR ERBB2
VIM EPCAM KRT8 KRT18 KRT19 CDH1 CDH2 FN1
LDHA ENO1 PGK1 ALDOA TPI1 SLC2A1 SLC3A2 EIF4A1
""".split()


def workbook_conditions(archive):
    workbook = openpyxl.load_workbook(
        BytesIO(archive.read("Supplementary Tables.xlsx")), read_only=True, data_only=True
    )
    concentrations = {
        row[0]: (n, row) for n, row in enumerate(workbook["Supplementary Table 3"].values, 1)
    }
    records = []
    for number, row in enumerate(workbook["Supplementary Table 2"].values, 1):
        if row[0] != 10:
            continue
        drug = row[1]
        name3 = {"AZD5591": "AZD5991"}.get(drug, drug)
        table3_row, dose = concentrations.get(name3, (None, (None,) * 4))
        if drug != "DMSO":
            assert dose[0] is not None
        records.append(dict(drug=drug, table2_row=number, hour=row[2], pool_input=row[3],
                            recovered=row[4], table3_row=table3_row, table3_drug=dose[0],
                            rna_dose_um=dose[1], supplier=dose[3]))
    workbook.close()
    return pd.DataFrame(records).set_index("drug")


def group_profiles(archive, drug, recovered):
    prefix = f"{drug}_expt10"
    with ZipFile(BytesIO(archive.read(f"{prefix}.zip"))) as sample:
        features = pd.read_csv(sample.open(f"{prefix}/genes.tsv"), sep="\t", header=None)
        selected = features.loc[features[1].isin(GENES)].reset_index(names="row").set_index(1)
        assert selected.index.is_unique and set(selected.index) == set(GENES)
        rows = selected.loc[GENES, "row"].to_numpy()
        barcodes = pd.read_csv(sample.open(f"{prefix}/barcodes.tsv"), header=None)[0]
        raw_meta = pd.read_csv(sample.open(f"{prefix}/classifications.csv")).set_index("barcode")
        assert barcodes.is_unique and raw_meta.index.is_unique and set(barcodes) == set(raw_meta.index)
        meta = raw_meta.loc[barcodes]
        with sample.open(f"{prefix}/matrix.mtx") as handle:
            matrix = mmread(handle).tocsr()
    assert matrix.shape == (len(features), len(barcodes)) and matrix.shape[1] == recovered
    keep = (meta["cell_quality"].eq("normal") & meta["DepMap_ID"].notna()).to_numpy()
    depth = np.asarray(matrix.sum(axis=0)).ravel()[keep]
    assert np.all(depth > 0)
    expression = matrix[rows][:, keep].toarray().T
    expression = np.log1p(expression * (10000.0 / depth[:, None]))
    by_line = pd.DataFrame(expression, columns=GENES).groupby(meta["DepMap_ID"].to_numpy()[keep])
    notes = {"matrix_shape": list(matrix.shape), "matrix_nonzero": int(matrix.nnz),
             "normal_with_id": int(keep.sum()), "cell_lines_with_normal": by_line.ngroups}
    print(f"{drug}: {notes}", flush=True)
    return by_line.mean(), by_line.size(), notes


def main():
    location = Path(__file__).resolve().parent
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("archive", type=Path, nargs="?",
                      default=location.parents[2] / "datatset/MIX-Seq/10298696.zip")
    archive_path = args.parse_args().archive
    notes, rows, source, rna = {}, [], [], []
    with ZipFile(archive_path) as archive:
        conditions = workbook_conditions(archive)
        assert len(conditions) == 9 and set(conditions["hour"]) == {24}
        labels = rdata.read_rds(BytesIO(archive.read("all_CL_features.rds")))
        source_mean, source_n, notes["DMSO"] = group_profiles(
            archive, "DMSO", conditions.loc["DMSO", "recovered"]
        )
        for drug in sorted(conditions.index.difference(["DMSO"])):
            condition = conditions.loc[drug]
            treated_mean, treated_n, notes[drug] = group_profiles(archive, drug, condition["recovered"])
            table = labels[f"{drug}_expt10"].set_index("DEPMAP_ID", verify_integrity=True)
            eligible = table.loc[table["in_pool"].fillna(False) & table["sens"].notna()]
            common = sorted(set(eligible.index) & set(source_mean.index) & set(treated_mean.index))
            notes[drug].update(in_pool_labeled=len(eligible), paired_labeled=len(common))
            for cell in common:
                record = eligible.loc[cell]
                assert abs(record["sens"] - (1 - record["AUC_avg"])) < 1e-12
                rows.append(dict(drug=drug, cell=cell, ccle=record["CCLE_ID"],
                                 source_cells=int(source_n.loc[cell]), rna_cells=int(treated_n.loc[cell]),
                                 source_hour=int(conditions.loc["DMSO", "hour"]),
                                 treated_hour=int(condition["hour"]), rna_dose_um=float(condition["rna_dose_um"]),
                                 table3_drug=condition["table3_drug"], PRISM_AUC=record["PRISM_AUC"],
                                 GDSC_AUC=record["GDSC_AUC"], AUC_avg=record["AUC_avg"], activity=record["sens"]))
            source.extend(source_mean.loc[common].to_numpy())
            rna.extend(treated_mean.loc[common].to_numpy())
    pairs = pd.DataFrame(rows)
    assert not pairs.duplicated(["drug", "cell"]).any()
    pairs.to_csv(location / "mixseq-pairs.csv", index=False)
    conditions.to_csv(location / "mixseq-conditions.csv")
    with archive_path.open("rb") as f:
        archive_hash = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = {"archive": archive_path.name, "size_bytes": archive_path.stat().st_size,
               "sha256": archive_hash, "rows": len(pairs), "genes": GENES,
               "n_distinct_cell_lines": int(pairs["cell"].nunique()), "samples": notes}
    (location / "mixseq-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary = location / "mixseq-expt10.partial.npz"
    np.savez_compressed(temporary, source=np.asarray(source, np.float32), rna=np.asarray(rna, np.float32),
                        activity=pairs["activity"].to_numpy(dtype=np.float64),
                        drug=pairs["drug"].to_numpy(dtype=str), cell=pairs["cell"].to_numpy(dtype=str),
                        genes=np.array(GENES))
    temporary.replace(location / "mixseq-expt10.npz")
    print(f"Done: {len(pairs)} pairs x {len(GENES)} genes, {pairs['cell'].nunique()} cell lines.", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Missing constructor for R class")
    warnings.filterwarnings("ignore", message="Unknown extension is not supported")
    main()
