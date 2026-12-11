"""Restore the CHLA-9 population archive with the original preparation and frozen encoder."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


DATA = Path("/root/autodl-tmp")
LEGACY_HASH = "df3fcdb5a188c87adb47ced75c9b98fd5ce5031dec151885fad882caaed16df9"
INPUTS_HASH = "b40cbca01d553e0d47ba3df92ced57757d9ceab3f41a14c2af6af2981ea179e6"
BANK_HASH = "1ce6a0f4498eabf7df146d16ee431b11448364935acd2d6d5b5c0df10e26be03"
REBUILT_BANK_HASH = "9749ab5b35e2077620454605599344fa81a816315eee457962584ef78bc46ec8"
TRAIN_SOURCE_HASH = "dced570cc45ed9a67bc0637af220545d2c4876f7eddb9253d813503e35534fb6"
RAW_STATIC_HASH = "5d789afa9e24c9f1abd7022a0c5bac6d995e309fedf8a6c41d5a5559e8e5bc16"
ARCHIVE_HASH = "c5b9fbabf03319de8c3ab57a631fcd17eb89e4109c60c335e88b7ab3aab88365"


def bank_receipt(path, raw_static, digest, parent_hash):
    profiles = {BANK_HASH: "historical_bank", REBUILT_BANK_HASH: "new_server_frozen_parent_rebuild"}
    if digest not in profiles:
        raise ValueError(f"Unregistered static bank SHA-256: {digest}")
    with np.load(path, allow_pickle=False) as bank:
        split, donor, ids = (bank[k] for k in ("split", "donor", "source_id"))
        counts = {k: int((split == k).sum()) for k in np.unique(split)}
        train = split == "train"
        h = hashlib.sha256("\n".join(ids[train]).encode()).hexdigest()
        if (counts != {"train": 2080, "val": 32, "test": 16} or h != TRAIN_SOURCE_HASH
                or len(set(ids)) != len(ids) or len(set(donor[train])) != 19
                or set(donor[train]) & set(donor[~train]) or bank["z"].shape != (2128, 24)):
            raise ValueError("Incompatible Tabula samples, donor split, bag order or coordinate shape")
        np.testing.assert_array_equal(bank["row"], np.arange(len(ids)))
        raw_checked = raw_static.is_dir()
        if raw_checked:
            for k, src in (("donor","source_donor_id"), ("source_id","source_id"),
                           ("group","group_id"), ("split","split")):
                np.testing.assert_array_equal(bank[k], np.load(raw_static/(src+".npy"), allow_pickle=False))
    joint_summary = path.with_name("summary.json")
    source_record_checked = joint_summary.is_file()
    if source_record_checked:
        record = json.loads(joint_summary.read_bytes())
        if record["static_archive_hash"] != RAW_STATIC_HASH or record["parent_hash"] != parent_hash:
            raise ValueError("Joint summary disagrees with frozen parent or original Tabula source archive")
    return dict(profile=profiles[digest], static_bank_sha256=digest, historical_static_bank_sha256=BANK_HASH,
                split_counts=counts, train_donors=19, train_source_ids_sha256=h,
                raw_metadata_all_rows_compared=raw_checked, joint_source_record_compared=source_record_checked)


def main(args):
    if hashlib.sha256(args.legacy.read_bytes()).hexdigest() != LEGACY_HASH:
        raise ValueError("Expected the archived 2026-12-10 transfer.py")
    spec = importlib.util.spec_from_file_location("chla_legacy", args.legacy)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    bank = bank_receipt(args.static_bank, args.static_source, old.sha(args.static_bank), old.TABULA)
    data, audit = old.prepare(args)
    input_hash = hashlib.sha256(json.dumps(audit["source_files"], sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
    if input_hash != INPUTS_HASH:
        raise ValueError("The eleven author RDS files differ from the archived inputs")
    state, weights = old.static_states(data, args)
    if (data["replicates"].shape != (36, 48, 3) or state.shape != (73, 8)
            or data["observed"].sum() != 2033 or not np.isfinite(state).all()):
        raise ValueError("Restored RNA, lineage, action or frozen-state coverage differs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, suffix=".npz", delete=False) as output:
        temp = Path(output.name)
    try:
        np.savez_compressed(temp, **data, static_z=state, **weights)
        digest = old.sha(temp)
        temp.replace(args.out)
    finally:
        temp.unlink(missing_ok=True)
    receipt = dict(output=str(args.out), sha256=digest, prior_sha256=ARCHIVE_HASH,
                   byte_identical=(digest == ARCHIVE_HASH), source_files_sha256=input_hash,
                   parent_sha256=old.TABULA, catalog_sha256=old.CATALOG, static_bank=bank,
                   source_rows=36, screened_actions=48, measured_genes=2033, frozen_state_shape=list(state.shape))
    args.out.with_suffix(".rebuild.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy", type=Path, required=True, help="Original 2026-12-10-lineage-action-transfer/transfer.py")
    p.add_argument("--raw", type=Path, default=DATA/"lcw_stage2_direction100_20261204/raw/es")
    p.add_argument("--catalog", type=Path, default=DATA/"lcw_corpora_20261204/catalog/genes.tsv")
    p.add_argument("--parent", type=Path, default=DATA/"lcw_state_law.6orkOt2q/tabula-parent.pt")
    p.add_argument("--static-bank", type=Path, default=DATA/"lcw_rna_pretrain_dynamics_20261210/joint/static.npz")
    p.add_argument("--static-source", type=Path, default=DATA/"lcw_corpora_20261204/pilot/static",
                   help="Compare all bank metadata rows to this raw Tabula directory when present")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True, help="Destination populations.npz file")
    main(p.parse_args())
