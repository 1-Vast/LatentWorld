# Independent single-action paper comparison

## Question and frozen inputs

Given a population's contemporary vehicle RNA and a named, previously observed compound, predict the mean RNA after 24 hours of exposure in a cell context whose treated cells were excluded from action fitting. Use the authors' five-thousand-position, log-normalized expression space. This endpoint provides a single-action generalization test. Results from a second action after a shared first treatment are recorded in the sibling studies. [Wei et al., online 2025, Nature Methods 2026](https://doi.org/10.1038/s41592-025-02980-0) · [Author OOD code and scope](https://github.com/bm2-lab/scPerturBench/tree/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Cellular_context_generalization/o.o.d.)

| Dataset | Independent unit in this evaluation | Matched test queries | Model-visible test measurements |
|---|---|---:|---|
| sci-Plex3 author file | Entire A549, K562 or MCF7 line held out, train on the remaining lines | 27 line × known drug | Vehicle cells for the held line. No test treatment cells during fitting. The four concentrations are pooled within drug as in the paper. |
| KaggleCrossCell author file | Entire CD4, CD8, myeloid, NK or regulatory T context held out for action fitting. The three donors contribute across types. | 24 observed type × known drug | Vehicle cells for the held type. Train the same model using other types' donor-specific population profiles. All ten actions have another training type with that treatment. |

The science underlying the two datasets predates this paper. The project previously used sci-Plex3. The PBMC panel was selected during this episode, after fixing the source model and before opening its held-out prediction scores. A cell type held out during drug training can be related to blood cells in representation pretraining. [Authors' processed files](https://doi.org/10.6084/m9.figshare.28143422) · [OpenProblems PBMC primary study](https://papers.nips.cc/paper_files/paper/2024/hash/24c4d51f3ef48dd2dbab78243ecb26a1-Abstract-Datasets_and_Benchmarks_Track.html) · [Original sci-Plex assay](https://doi.org/10.1126/science.aax6234)

## Gene axes and comparison groups

1. The nominal 5,000 **output positions** are common throughout a given benchmark file. A global permutation shared by all methods preserves the mean-squared error and the change correlation across those positions.
2. The input to the pretrained RNA state uses the intersection of its 1,024 identifiers with independently confirmed coordinates in the paper file. The mean of the visible vehicle population over the full output panel is also used as an absolute endpoint anchor for methods which predict offsets. This readout exposes more than the encoder intersection. In sci-Plex3 the prior raw-barcode cross-check established 2,699 named genes at measured positions, 103 of which overlap the pretrained coordinate system. The raw-file-expanded 1,024-input results of earlier research are outside this episode's main comparison.
3. The PBMC matrix and the independent OpenProblems count file use different cell identifiers. Two disjoint sets of RNA detections in vehicle cells are preregistered for cross-file matching. Each evaluated gene must be independently supported by the other bank, have at least four positive and four negative cells in each matched donor, and uniquely match its coordinate among the original source genes. Count profiles and drug outcomes for held treated cells play no role in selecting the validated input axis. A file-wide result is still an absolute prediction over the measured positions.

## Models and frozen decisions

Use the original author single-hidden-layer MLP training function and class from the pinned release. The only changes outside those definitions are file paths, seeding, matching input coordinates when requested, and evaluation on population means. Fit the paper's PCA/ridge comparator by drug using paired-by-position slices within training contexts, preserving the author's data pairing convention. Archive these new runs separately from the author-reported results. The source's reported table for 5,000 positions supplies per-condition change correlations for other benchmarked methods. Its normalized performance ranks must not be treated as raw endpoint MSE. [Author MLP](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Cellular_context_generalization/o.o.d./baseMLP.py) · [Author ridge](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Cellular_context_generalization/o.o.d./baseReg.py) · [Author scores](https://github.com/bm2-lab/scPerturBench/tree/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Results/Cellular_context_ood)

The separate `cellular_ood_distance5000.csv` supplies raw MSE. Its column labelled `pearson_distance` equals the signed PCC from `cellular_ood_performance_top5000.csv` clipped at zero on the matched rows. Use the latter for signed PCC. `author_scores.py` checks both Git blob identities, every study query, all vehicle/treated cell counts of the control comparator and agreement of its raw MSE with the physical vehicle measurements within rounding. [Raw MSE](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Results/Cellular_context_ood/cellular_ood_distance5000.csv) · [Signed change correlation](https://github.com/bm2-lab/scPerturBench/blob/63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77/Results/Cellular_context_ood/cellular_ood_performance_top5000.csv)

Retain the vehicle-expression baseline, training-only drug change, and a direct endpoint with the same full vehicle readout. The direct model uses an RNA-by-drug kernel on the encoder-eligible inputs, with correction strengths selected by leaving one training context out. Compare Stage 1 paired, RNA only, and randomly initialized representation followed by the same natural-transition training. Stage 2 uses the same actual 24-hour interval, one-hot drug action, original shared transition and fixed 140 updates. Per-drug common changes average equally over measured donor replicates within source type and then across available source types. Each held context receives its own model.

Collect endpoint MSE and Pearson correlation between predicted and observed drug-induced changes across genes. A constant predicted change has no defined correlation, so retain metric coverage. Report all observed queries and an equal-type summary when the menus differ. The 24 PBMC queries do not count as 24 independent biological backgrounds. Freeze the short run, and choose extended pretraining checkpoints using pretraining-source validation. Neither benchmark selects the pretraining checkpoint.

## Supplemental donor diagnostic

This diagnostic was added after the short pooled results, before examining donor-specific prediction performance. At each held cell type, use each donor's own vehicle population and the same frozen checkpoint and action head. For each drug observed in at least two donors, compare the difference of two donors' observed 24-hour drug-minus-vehicle profiles with the difference predicted from their separate vehicles. Compare against predicting zero donor difference and swapping the two donors' predicted changes. Score all available pairs, then repeat with at least 16 measured treated cells per donor and with at least 16 in the vehicle of each. Average first within a type and drug, then across eligible conditions. The three donors also appear in other cell types used to train the action adapter. No donor identity is given as an input, and no fitted weights or hyperparameters will depend on this diagnostic.

## Reproducing the PBMC comparison on the authorized server

The preserved working directory is `/root/autodl-tmp/lcw_paperbench150_20261203.6sLEtB`. It contains both source H5AD files, their fingerprints, the verified coordinate map, checkpoint-specific decisions, per-condition predicted vectors and action-adapted parameters. `kaggle-obs.npz` exposes anonymized donor, type, drug, dose, hours, plate, well and library. A line in `KagglePanel.labels` is ordered as `(cell type, drug)`; `panel.fold(held)` yields all training row indices and test vehicles only. Directly accessible origin and target group profiles for a particular condition are the corresponding within-group arithmetic means of `kaggle-expr.npy` in log-normalized expression space; test treatment means are needed only for evaluation.

Use a fresh output folder to run the frozen final configuration. For short weights, substitute `"$NATIVE/run"` for `"$NATIVE/selected"`. The small author MLP and PCA/ridge runs use the same server's base Python and scikit-learn dependency directories as the publication comparator archive.

```bash
ARCHIVE=/root/autodl-tmp/lcw_paperbench150_20261203.6sLEtB
NATIVE=/root/autodl-tmp/lcw_midstate150_20261203
PY=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
REPLAY=$(mktemp -d /root/autodl-tmp/lcw_paper_replay.XXXXXX)
cd "$REPLAY"
ln -s "$ARCHIVE"/KaggleCrossCell.h5ad* "$ARCHIVE"/op-source.h5ad "$ARCHIVE"/published-distance5000.csv .
cp "$ARCHIVE"/*.py .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" kaggle.py prepare
"$PY" verify_symbols.py
"$PY" author_scores.py
"$PY" direct.py --kaggle . --verified verified-symbols.npz --out kaggle-direct
PYTHONPATH=/root/autodl-tmp/lcw_three_tests_20261202a/deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps /root/miniconda3/bin/python matched_authors.py --kaggle . --full-axis --out authors-kaggle5000
PYTHONPATH=/root/autodl-tmp/lcw_three_tests_20261202a/deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps /root/miniconda3/bin/python matched_authors.py --kaggle . --verified verified-symbols.npz --out authors-kaggle-input
"$PY" kaggle.py train --weights "$NATIVE/selected" --verified verified-symbols.npz --out kaggle-replay
"$PY" kaggle.py evaluate --out kaggle-replay --verified verified-symbols.npz
"$PY" verify_external.py --out kaggle-replay --native "$NATIVE" --weights "$NATIVE/selected"
"$PY" anchor_diagnostic.py --folder kaggle-replay
"$PY" donor_contrast.py --folder kaggle-replay --native "$NATIVE" --weights "$NATIVE/selected"
```

The forensic baseline replay is separate from the prediction evaluation. `historical_ridge.py` repeats 51 fits per seed on CPU, with fixed seeds 42 and 1. `matched_authors.py --full-axis --historical-source "$ARCHIVE/original-mlp-verified.py"` runs the MLP on the same data using the former release, which intentionally fits the reversed direction. For PBMC specify `--kaggle . --out authors-archived-mlp-kaggle`; for sci-Plex3 specify `--out authors-archived-mlp-sciplex`. Run `historical_mlp_scores.py` after both finish. The historical script SHA-256 is `111d5ed16a818f114588a8553e9444f17c60e9c11e533abda213ec23927355cf`. [Original source](https://github.com/bm2-lab/scPerturBench/blob/6e24e7a/Cellular_context_generalization/o.o.d./baseMLP.py) · [Correction and author confirmation](https://github.com/bm2-lab/scPerturBench/issues/13#issuecomment-5661050311)
