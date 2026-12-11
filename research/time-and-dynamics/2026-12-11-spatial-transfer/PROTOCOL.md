# Does the frozen late RNA update transfer to a different tumor and time interval?

This external test freezes the source retention rate and gene panel before reading target RNA. The reference experiment found that an observed late WM4237-1 tumor RNA profile contracted toward the untreated baseline over the following 35 days. Its same-budget direct exponential predictor gives the identical endpoint. The transfer question is whether the magnitude and direction of the correction persist in independent mice, across two physical horizons and in another patient-derived melanoma. [Source experiment](../2026-12-11-sustained-rna-flow/REPORT.md) · [Independent spatial study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11875961/)

## Source and biological units

The target is GSE245582, BioProject PRJNA1029019. Its 24 Visium sections come from 12 harvested mice. Each mouse contributed two adjacent sections of the same tumor. Mice at successive stages are different recipients. The target WM4237-1 experiment uses the same patient-derived background as GSE299589, in a distinct experiment with nonoverlapping mouse IDs. WM4007 is another patient-derived model. The MeRLin authors also cited the published spatial dataset in their biological characterization. The present score evaluates transfer of a quantitative prediction rule. [NCBI BioProject](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1029019) · [MeRLin paper](https://doi.org/10.1186/s12943-026-02622-9)

| Model and sample | Stage | Day | Mouse | Adjacent-section GSMs |
|---|---|---:|---:|---|
| WM4237-1 untreated | T0 | 0 | 197 | 7845287, 7845288 |
| WM4237-1 sustained therapy | T1 | 14 | 229 | 7845289, 7845290 |
| WM4237-1 sustained therapy | T2 | 42 | 211 | 7845291, 7845292 |
| WM4237-1 sustained therapy | T3 | 70 | 221 | 7845293, 7845294 |
| WM4237-1 sustained therapy | T4 | 94 | 214 | 7845295, 7845296 |
| WM4237-1 vehicle | TC | 42 | 207 | 7845285, 7845286 |
| WM4007 untreated | T0 | 0 | 484 | 7845299, 7845300 |
| WM4007 sustained therapy | T1 | 14 | 426 | 7845301, 7845302 |
| WM4007 sustained therapy | T2 | 44 | 437 | 7845303, 7845304 |
| WM4007 sustained therapy | T3 | 73 | 17 | 7845305, 7845306 |
| WM4007 sustained therapy | T4 | 133 | 6 | 7845307, 7845308 |
| WM4007 vehicle | TC | 38 | 439 | 7845297, 7845298 |

The sustained exposure is the published dabrafenib/trametinib combination. TC is a parallel vehicle recipient at one age and is kept out of fitting and the primary endpoint. WM4007 vehicle and T2 differ by six days. A treatment switch, unit-specific future trajectory, matched untreated time series and second-action decision cannot be identified in this design. The two target tumors receive separate descriptive results. There is one mouse per model and treatment time. Gene, spot, section and repeated horizon counts cannot estimate a confidence interval across recipient mice.

## Inputs and target exposure

The official family SOFT supplies the model, treatment, day, mouse and direct URLs. The official archive index supplies every compressed byte length. Each of the 96 count-related URLs served the requested byte range on 2026-12-11. The 24 matrices total 847,305,889 bytes. The 24 matrices and their feature, barcode and tissue-position files total 862,277,825 bytes. We retain only these files. The source metadata hashes and exact per-section filenames and sizes are frozen in the manifest. The per-sample file servers supply byte length and modification timestamps. Full SHA-256 receipts are computed on the authorized server after byte-length and gzip CRC checks. [Frozen source manifest](source_manifest.json) · [GEO metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245582/soft/GSE245582_family.soft.gz) · [Official file index](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245582/suppl/filelist.txt)

The submitted matrices contain combined human and mouse counts. Admit human Ensembl gene-expression features and spatial barcodes flagged in tissue. Join positions to matrix columns by barcode. In the WM4007 baseline slide GSM7845299, the metadata has 36,601 human and 32,285 mouse features and marks 1,661 of 4,992 spots in tissue. Sum raw counts across the two sections from the same mouse, then compute log1p(10,000 × per-gene counts / total human tissue counts). Preserve separate section totals for technical sensitivity. Different tissues or human-cell abundances can induce differences in the aggregate. Source/target symbols used to score must have one-to-one identifiers in the admitted panel. Target labels do not choose features. [GEO assay](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7845299)

## Frozen timing and comparisons

At T2 write one state from the T2 cut and the model's own T0 baseline. Use it unchanged to forecast T3 and T4. The two horizons are 28 and 52 days for WM4237-1, and 29 and 89 days for WM4007. At T3 update that same state from the new observation and forecast T4 again. The second interval is 24 days for WM4237-1 and 60 days for WM4007. Scoring each horizon compares predicted with observed population RNA changes since T2 or T3. Also report endpoint RMSE and error by model. Score the open-loop and updated T4 forecasts against the same actual T4 endpoint to isolate what the new measurement contributes.

Independently score future change using the actual measured cut as the common anchor for every model. Its error is algebraically identical to the absolute future endpoint error. Report this alongside the change computed from each model's own estimated cut. With future and cut readout errors e_F and e_C, the latter has mean squared error mean(e_F²)+mean(e_C²)−2mean(e_F e_C). Save the cut readout RMSE and the cross moment to distinguish improvement in extrapolation from cancellation between two reconstruction errors. The compact models use measured output genes at the cut exclusively for scoring.

Use the median of the 27 previously fitted source retention factors, each referring to 36 days. Let this frozen value be q and let z = x_cut − x_0. The one shared rate sends z to q^(Δ/36)z and reads x_0 + z(Δ). The two models each supply their own initial baseline. Score a source-selected, human one-to-one RNA panel from the preceding experiment. The full observed cut corresponds to a full-RNA observation budget. Write a separate result for compact input-only models when their source-fitted readout can be applied without target-label tuning.

The unique median is q = 0.4718962805074314 in source fold (0, 1, 1). Freeze its 2,048-symbol full readout, its static and source-time PCA encoders at ranks two and four, its two supervised stage displacement directions, and its 179-input direct ridge. One fitted encoder and readout defines each compact state. At target T0, record its baseline output levels. At later cuts only the source-designated input genes enter each compact model. Unique matching symbols define the transfer. Omitted input symbols contribute zero centered displacement, and missing or ambiguous output symbols are excluded from scoring and recorded. All compact methods score the same available subset of 128 outputs. The time rule is identical across representations. [Source calibration folds](../2026-12-11-sustained-rna-flow/late_scores.json) · [Source compression](../2026-12-11-sustained-rna-flow/COMPRESSION_RESULTS.md)

Compare a cut carry, return to the target model's T0, matching direct exponential, source-rate-matched linear retention and direct continuation of the last measured target slope. The linear retention is 1+(q−1)Δ/36. The slope uses only the immediately preceding observed target interval with equal measurement access. Also evaluate an adaptive direct exponential rate from the visible target displacement projected onto the previous displacement. Until T2 this uses T0/T1/T2. At T3 it uses T0/T2/T3. Clip the projected ratio to the same source range [0.001, 1]. This is an independent strong control with an extra target-calibration opportunity from the shared observation history. No frozen-source rate or model parameters are selected on these outcomes. An exact tie with exponential direct attributes no gain to integration. The use of equivalent physical time within each model does not align biology across the two backgrounds.

If the frozen rate loses to carry or same-budget direct in a patient model, restrict the resulting claim to the units and horizons where it succeeded. An optional retrospective geometric ceiling projects the true later displacement onto the current displacement. This diagnoses direction loss and provides no admissible prediction. No spatial features, tissue images, clinical labels or target outcome-trained models enter the transfer test.
