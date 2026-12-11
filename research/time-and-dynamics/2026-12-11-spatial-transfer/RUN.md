# Reproduce the transfer on the authorized research server

Put `prepare_spatial.py`, `source_manifest.json`, `transfer.py` and `verify_spatial.py` in the new remote work directory. The source directory already contains the independently fitted bulk results. The interpreter needs NumPy and pandas.

```bash
cd /root/autodl-tmp/lcw_spatial_transfer_20261211
P=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/embedding_deps:/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages
$P -Bu prepare_spatial.py . --jobs 4
$P -Bu transfer.py mouse_counts.npz /root/autodl-tmp/lcw_sustained_rna_flow_20261211 external_result
$P -Bu verify_spatial.py mouse_counts.npz /root/autodl-tmp/lcw_sustained_rna_flow_20261211/compression_result/fold_0_1_1.npz external_result
sha256sum source_manifest.json prepare_spatial.py transfer.py verify_spatial.py raw_receipt.json prepared_receipt.json mouse_counts.npz external_result/predictions.npz external_result/scores.json external_result/verification.json > evidence.sha256
```

The acquisition command resumes valid partial files under `files/`, verifies the SHA-256 of already receipted files and runs one count aggregation at a time. Its `--fetch-only` option stops after the 96 compressed-file receipts. A single overall lock serializes concurrent launches into the same directory. Four workers maintain separate transfers, using at most 8 MiB per range, 256 KiB per read and 150,000 matrix entries per aggregation chunk. If a partial file fails a source identity check, keep that partial as evidence and resume with a new work directory or a clean, source-verified copy of the affected input.

`mouse_counts.npz` retains per-section and pooled per-mouse counts, stable human IDs and symbols. `prepared_receipt.json` records the number of tissue spots and UMIs for every section. `external_result/predictions.npz` contains each saved T2 and updated T3 state, open-loop predictions, updated predictions, relevant observations and truth. `external_result/scores.json` includes the frozen source rate, effective panel coverage, all horizon scores, direct endpoint equivalence, interval replay and paired T4 update gains. Only compact results and receipts are needed in the local research archive.
