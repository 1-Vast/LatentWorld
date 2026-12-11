# E05 sci-Plex3 runbook

This retrospective experiment forecasts the mean RNA profile of a treatment well using a physically separate, contemporaneous vehicle well and recorded assay-condition metadata. The companion vehicle well defines the evaluation difference. Each treatment well is scored twice, by reversing the roles of the two vehicle wells. The physical treatment well remains the target in both orientations. Both orientations stay in the same fold and carry equal weight.

## Data inputs

- The public screen is in GEO GSE139944, sample GSM4150378. Srivatsan et al. (2020), DOI `10.1126/science.aax6234`, describes pooling for combinatorial-index sequencing, biological duplicates, changed layouts and the separate 72 h A549 subset. The sample-level GEO summary describes the 24 h screen, and the H5AD marks the separate 72 h extension. [GEO sample GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378) · [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/)
- The run checks the archived H5AD and computed cache at the server paths below. It verifies that all raw cells map to consistent well metadata, that the observed Ensembl columns match the raw axis and that cell-count-weighted physical control means reconstruct the cached pooled controls. The expression cache gives the well mean of per-cell `log1p(CP10k)` using the original count library as the denominator. The masked Ensembl entry is excluded from every loss and metric.
- The warm-start file is E04 `a2-full-s19/step-5000.pt`. It was trained on single-cell static observations from 818,188 Tabula Sapiens training cells. The D1 inputs use the same gene ordering after checking both axes, with 2,047 available genes. The D1 normalization denominator and input granularity differ across corpora. The fixed E04 centering and scales travel with the warm-start encoder. The scratch encoder uses training-only mean and scaling from the D1 well observations.
- For testing, two folds hold an entire reported replicate each. The 24 h held-cell-line folds leave out all plates for one line while both reported replicates remain in each side of the split. Exact physical well identifiers are `(plate, well)`. A plate has one shared reference group, two vehicle wells and 94 treatments. The shared sequencing pool across the study limits independence claims even where physical plates and replicate blocks are disjoint.

## Commands

Run from `/root/autodl-tmp/lw_state_007/20261208/e05` with CUDA. The historical Python 3.10 environment includes PyTorch 2.5.1+cu121, SciPy, NumPy, pandas and h5py. Place `e05_response.py`, `e05_score.py`, `e04_model.py` and `e05_response.json` under `code/`. The following paths use the verified layout from this run.

```bash
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
cache=/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz
raw=/root/autodl-tmp/datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad
warm=../e04/results/a2-full-s19/step-5000.pt
axis=../e04/data/axis.tsv
common=(code/e05_response.py --config code/e05_response.json --cache "$cache" --raw "$raw")
"$py" "${common[@]}" --out results/warm --checkpoint "$warm" --checkpoint-axis "$axis"
"$py" "${common[@]}" --out results/scratch --arms B2_true_response
"$py" code/e05_score.py --root results --out results/score
```

Use the original output folder and identical flags to resume from each arm's `last.pt`. This stores the optimizer, CUDA RNG state and unique observation counters. The early smoke test used five whole plates, seed 19 and two updates. The formal arms used 600 updates of batch size 128. All optimized arms reuse the seeded observation schedule. The static encoder control sees exactly the same physical wells and optimization steps as the joint model, with a reconstruction-only gradient. Its effective backward-pass cost is smaller, since the response branch contributes no gradient.

The two data scale settings take the first five and 21 plates of a fixed random permutation of the training plates. These settings use the same seed, number of updates and held replicate. The number of in-domain conditions available to static and supervised arms can change when training plates are removed. The 1,800-update run keeps the same training and evaluation wells as the 600-update run.

```bash
for n in 5 21; do
  "$py" "${common[@]}" --out "results/scale-$n" --fold hold_rep1 --seed 19 \
      --arms B2_true_response --train-plates "$n" --checkpoint "$warm" --checkpoint-axis "$axis"
done
"$py" "${common[@]}" --out results/scale-compute --fold hold_rep1 --seed 19 \
  --arms B2_true_response --steps 1800 --checkpoint "$warm" --checkpoint-axis "$axis"
"$py" code/e05_score.py --root results --out results/score-scale \
  --runs scale-5 scale-21 scale-compute
```

## Artifacts and interpretation

- `results/{warm,scratch}/hold_*/split.json` identifies source groups and exposures. The corresponding `wells.csv` and `targets.npz` store physical well IDs and cell-count metadata on the server. `*-head.npz` and `*-reader.npz` hold per-orientation predicted absolute endpoints and differences. Exact conditions seen in training have their empirical means computed solely there. Held-line common controls first pool cases across the other lines at the same compound, dose and time. The common-supervision training arm sees plate-excluded means, using the cross-line and metadata fallbacks recorded in each split manifest.
- `last.pt` supports a resume. `encoder.pt` exposes an E04-compatible `model` and `config`, plus the recorded pretraining arm and D0 initializer fingerprint. The D2 transfer input remains a measured start state. Continued exposure to the matched contemporaneous assay center at test time is a property of E05 alone.
- `e05_score.py` independently checks the control orientations, verifies train/test physical IDs disjoint, masks the unavailable gene and scores all frozen predictions. It evaluates errors in the original expression units, contrast errors for matching conditions across lines and correction alignment to the common baseline. Results aggregate both orientations within actual physical groups. Data from two reported replicate blocks in a single study supports descriptive comparisons.
- `results/replay/verification.json` compares four prediction arrays produced from a saved step-600 GPU checkpoint to the original exports. `results/source.sha256` tracks the source H5AD and execution files. `logs/` includes the failed smoke import and the failed unique-well-name check. The latter identified reuse of the layout-specific well name and led to the composite physical key.
