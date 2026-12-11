# Reproduce the 6-hour U2OS washout evaluation

Run on the authorized server. The source is the official GEO family record and processed count table. The table has 14,586,789 compressed bytes. Use the author's published gzip without translating the counts or reassigning samples. [GEO accession](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342354)

```bash
cd /root/autodl-tmp/lcw_washout_state_transfer_20261211
P=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/embedding_deps:/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

raw=raw/GSE342354_Processed_data.txt.gz
if [ ! -s "$raw" ]; then raw="$raw.assembled"; fi
if [ ! -s "$raw" ]; then raw=raw/GSE342354_Processed_data.txt.gz.tail; fi
gzip -t "$raw"
$P -B washout.py raw/GSE342354_family.soft.gz "$raw" tail_result
$P -B verify_scores.py tail_result tail_verification.json
```

The authorized-server archive stores the raw gzip, GEO sample metadata, gene lists, held observations, the cached hour-1 forecasts and both kinds of hour-6 prediction. The local archive stores aggregate metrics, the unit-level score replay and checksums. `resume_fetch.py` documents the byte-range recovery used for an interrupted transfer. Its ranged responses must match the frozen source modification time, total size and requested offsets. It publishes the gzip only after completing the gzip integrity check.
