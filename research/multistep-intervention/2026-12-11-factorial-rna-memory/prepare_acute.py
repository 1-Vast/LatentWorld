"""Prepare the 84 paired human vastus lateralis RNA biopsies in GSE120862."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from load_a549 import source


BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120862"
PLATFORMS = {
    "GPL16791": ("Illumina HiSeq 2500", "1629cf2cff77eef019024f34c7711fa607177e14a9b2fd36631b002e1481f7b9"),
    "GPL18573": ("NextSeq 500", "24a874940dd06d27a30eeae93cb2b93ccdc6e0ed77f7f39c6a34bc10648005c5"),
}
LAB_IDS = ("1", "3", "4", "5", "7", "8", "9")
EXPRESSION = BASE + "/suppl/GSE120862_FPKM.txt.gz"


def samples(path, platform):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if len(r) > 1 and r[0].startswith("!Sample_")]
    fields = {r[0].removeprefix("!Sample_"): r[1:] for r in rows}
    records = []
    for j, title in enumerate(fields["title"]):
        history, time, role, person = title.split("_")
        chars = dict(r[j+1].split(": ", 1) for r in rows if r[0] == "!Sample_characteristics_ch1")
        stage = ("baseline", "+1h", "+4h").index(time)
        action = ("NE", "Ex").index(role)
        h = ("untrained", "trained").index(history)
        assert chars["individual"] == person and chars["training status"] == history
        assert chars["time point"] == ("baseline", "+1 h after exercise", "+4 h after exercise")[stage]
        assert chars["exercised/non-exercised muscle"] == ("non-exercised (NE)", "exercised (Ex)")[action]
        assert chars["tissue"] == "skeletal muscle" and chars["Sex"] == "male"
        assert fields["platform_id"][j] == platform and fields["instrument_model"][j] == PLATFORMS[platform][0]
        assert fields["library_strategy"][j] == "RNA-Seq"
        # The source library numbers omit three original volunteers. They differ
        # from the seven public individual numbers but agree on every within-person pair.
        raw = fields["description"][j]
        lab = LAB_IDS[int(person)-1]
        coded = lab + ("D", "P")[h] + ("", "R")[action] + ("0", "2", "3")[stage]
        assert raw.split("_")[0] == coded
        lane = ""
        if platform == "GPL16791":
            assert int(person) <= 4
            lane = raw.split("_")[-1]
            assert lane == "L00"+str(1+h+2*(int(person)>=3))
        else:
            assert int(person) >= 5 and raw == coded
        relations = [r[j+1] for r in rows if r[0] == "!Sample_relation"]
        srx = next(re.search(r"SRX\d+", s).group() for s in relations if s.startswith("SRA:"))
        bio = next(re.search(r"SAMN\d+", s).group() for s in relations if s.startswith("BioSample:"))
        records.append(dict(gsm=fields["geo_accession"][j], sample=title, unit=person, lab_unit=lab,
            source_sample_id=raw, biosample=bio, experiment=srx, platform=platform, instrument=PLATFORMS[platform][0],
            lane=lane, sex="male", age=int(chars["age"]), history=h, action=action, stage=stage,
            physical_leg=("left", "right")[action], time_label=time))
    return records


def main(raw, out):
    raw.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    registry, urls = [], {}
    for gpl, (_, digest) in PLATFORMS.items():
        url = f"{BASE}/matrix/GSE120862-{gpl}_series_matrix.txt.gz"
        path = source(raw, url, sha256, digest)
        registry.extend(samples(path, gpl))
        urls[url] = digest
    reg = pd.DataFrame(registry).sort_values("gsm", ignore_index=True)
    assert list(reg.gsm) == [f"GSM{i}" for i in range(3417304, 3417388)]
    assert all(reg[k].is_unique for k in ("sample", "biosample", "experiment", "source_sample_id"))
    assert not reg.duplicated(["unit", "history", "action", "stage"]).any()
    assert reg.groupby("unit").size().tolist() == [12]*7
    path = source(raw, EXPRESSION)
    if path.stat().st_size != 19104973:
        raise ValueError(f"Unexpected size of the deposited FPKM table: {path}")
    urls[EXPRESSION] = sha256(path.read_bytes()).hexdigest()
    table = pd.read_csv(path, sep="\t", dtype={"gene_id": str, "gene_name": str})
    assert list(table.columns[:2]) == ["gene_id", "gene_name"]
    assert set(table.columns[2:]) == set(reg["sample"]) and len(table.columns) == 86
    # Resolve features by identifier only. No response- or time-dependent inclusion.
    good = table.gene_id.notna() & ~table.gene_id.duplicated(keep=False)
    axis = table.loc[good]
    gene = axis.gene_id.to_numpy(str)
    fpkm = axis[reg["sample"].to_list()].to_numpy(dtype=float).T.copy()
    observed = np.isfinite(fpkm)
    assert len(gene) > 0 and np.all(fpkm[observed] >= 0) and not np.any(np.isinf(fpkm))
    arrays = {k: reg[k].to_numpy(int if k in ("age", "history", "action", "stage") else str) for k in reg}
    np.savez_compressed(out, expression=np.log1p(fpkm), fpkm=fpkm, observed=observed,
        gene=gene, gene_symbol=axis.gene_name.fillna("").to_numpy(str),
        gene_source_row=np.flatnonzero(good), **arrays)
    reg.to_csv(out.with_suffix(".samples.tsv"), index=False, sep="\t")
    receipt = dict(geo="GSE120862", bio_project="PRJNA494771", paper="https://doi.org/10.1152/ajpendo.00449.2018",
        sources_sha256=urls, biopsies=len(reg), units=sorted(reg.unit.unique()), donors_by_platform={
            k: sorted(group.unit.unique()) for k, group in reg.groupby("platform")},
        genes=len(gene), source_features=len(table), rows_without_unique_id=int((~good).sum()),
        missing_fpkm_entries=int((~observed).sum()), scale="Natural log1p of the deposited gene FPKM. One biopsy per sample.",
        time="Stage 0 before the 60-minute unilateral exercise, stages 1/2 at 1/4 hours following its end. A +2-minute biopsy was outside RNA-seq.",
        pairs="Each donor has six biopsies before and six after bilateral training. The right exercised and left non-exercised legs were sampled at each time. The control shares systemic exercise exposure. No untreated training-period cohort.",
        confounding="Sequencer is nested in donor. HiSeq library lane changes with training period within donor. NextSeq library names lack a lane identifier.")
    out.with_suffix(".source.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Destination acute.npz")
    main(**vars(parser.parse_args()))
