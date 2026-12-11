# C2C12 independent-study repeat panel

The frozen five-study muscle panel uses 45 bulk RNA samples measured at 0, 24, and 48 hours. Data filenames below are relative to the data directory passed with `--root`.

## Ready files

- `muscle_5study_0_24_48_rank.npz`: x[5,3,14284], rep[5,3,3,14284]. Preferred five-study panel.
- `muscle_4study_0_24_48_rank.npz`: x[4,3,14284], rep[4,3,3,14284], first four studies below, same gene universe.
- `muscle_72h_available_rank.npz`: x[1,4,14284], rep[1,4,3,14284]. Only GSE11415 actually measured 72 h. No interpolated 72 h values.

Keys: x, rep, groups, ids, genes, times, replicate_ids. Load with np.load, no pickle required. Each row is ONE study-level trajectory; the replicate axis is local to each time and never asserts matched wells across time. Main panel contains 45 observed deposited samples. Additional 72 h file contains three more observed samples. All chosen states have three replicates; NaN slots are supported but unnecessary here.

## Source and independence audit

| Study | Institution/publication | Baseline and samples | Repeat evidence |
|---|---|---|---|
| [GSE11415](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE11415) | Novartis; PMID18822150 | 90% confluent myoblast GSM288014–16; 24 h GSM288020–22; 48 h GSM288023–25 | Sample protocol explicitly states triplicate independent experiments. Unlogged GCRMA processed values. |
| [GSE16992](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16992) | McGill; PMID22147266 | 0hr_ctrl GSM425340–42; 24 h GSM425367–69; 48 h GSM425370–72 | Three deposited replicates; RMA processed values. GSE17038 shares PMID/contact/study and is not counted independently. |
| [GSE20059](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20059) | Fred Hutchinson/Tapscott; PMID20412780 | 95% confluent blasts GSM501384–86; 24 h GSM501387–89; 48 h GSM501390–92 | GEO design states triplicate total RNA samples. Baseline is pre-differentiation confluence proxy, not hours since medium switch. |
| [GSE224489](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE224489) | Huazhong Agricultural University; Mingyang Hu | GM GSM7025045–47; 24 h GSM7025051–53; 48 h GSM7025054–56 | Individual RNA count columns, processing says three replicates/time. Excludes merged bigwigs, ATAC and Hi-C. |
| [GSE294800](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE294800) | NYU Grossman; PMID40803287 | Cr0 D0 GSM8919957–59; D1 GSM8919960–62; D2 GSM8919963–65 | Explicit biological-replicate labels; untreated Cr0 only. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12376088/) describes triplicates and CPM processing. |

Independent means distinct deposited studies, institutions/publications and no selected shared GSMs. Independent cell-line ancestry is not proven. Replicate types are retained as reported; raw culture logs were not available. Normal differentiation protocols differ, including growth-medium/confluence baselines. This is a small cross-study generalization panel, not five donors or identical laboratory conditions.

## Mapping, normalization and receipts

[Selected GSMs and expression columns](selected_samples.tsv) lists 48 deposited samples, including three 72-hour samples from GSE11415 that were retained for a separate descriptive check. The five-study panel uses the 45 rows with time_h in {0, 24, 48}. The GEO URL for each row is formed by appending its gsm field to `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=`. [Study evidence](study_provenance.json) retains the deposited design and processing descriptions. [Input receipts](download_receipts.json) lists exact source URLs, file sizes and local SHA-256 hashes. [Panel manifest](panel_manifest.json) lists output shapes and local checksums. Names in both JSON manifests resolve relative to the external data directory.

The two official GEO platform annotation tables give probe-to-symbol mappings. The builder retains unambiguous gene symbols, preserves case and takes the median across probes for each gene. GSE224489 supplies its gene symbols in the feature IDs. GSE294800 supplies symbols as row names. Intersecting the five annotation sets gives 14,284 shared symbols. Each sample is ranked within this set, with average ranks for ties. The percentile is (rank − 0.5) / 14,284. The study-time mean averages its three observed profiles. Gene annotations, culture protocols and platform-specific biases can affect cross-study comparisons.

To reconstruct the panel from this directory, run the following commands with Python, requests, NumPy and pandas. Both commands take the same external data directory.

```sh
python fetch_sources.py --root data/muscle
python build_panel.py --root data/muscle
```

The [downloader](fetch_sources.py) retrieves the nine deposited source files, and the [builder](build_panel.py) writes expression arrays, derived annotation maps and sample tables. Selected GSMs are distinct across studies. Within-study rank correlations at 24 h ranged from 0.976 to 0.999 and characterize abundance agreement.
