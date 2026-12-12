# Public, retrospective functional checks

The main study locks for RNA are unaffected. We seek functional assays with a separate disturbance and readout. Use only author-posted aggregate, nonclinical measurements. Acquisition is directly into the authorized host, under incoming/function. The public journal links offered the supplements without an account or license acceptance. No redistribution of a matrix. A lack of publisher-provided checksums means the verified byte count and our own SHA-256 are the provenance evidence.

## CFTR-dependent ion transport

The [2024 study](https://doi.org/10.1016/j.jcf.2024.02.006) and [2026 study](https://doi.org/10.1016/j.jcf.2026.08.010) report 655 and 417 CFTR variants in cellular assays. The readout concerns a single function expressed relative to a reference. It is not evidence for clinical benefit or full reversal of disease. The common object is an assay panel of a baseline, an acute condition, a preceding paired-condition exposure and a combined readout. Treat the four measurements as dependent within variant. Check exact column semantics, condition ordering, variant overlap and replicate availability before scoring. The intended external check uses the second series excluding every overlapping variant, with a separate sensitivity analysis for shared functional labels. No primary-sequence design, patient records or wet-lab instructions. The second panel changes one component and may change selection. Keep a same-lab label throughout.

| Source | Remote file | HEAD bytes on 2026-12-12 |
|---|---|---:|
| [2024 supplementary workbook](https://ars.els-cdn.com/content/image/1-s2.0-S1569199324000213-mmc3.xlsx) | incoming/function/cf24.xlsx | 426996 |
| [2026 supplementary workbook](https://ars.els-cdn.com/content/image/1-s2.0-S1569199326037318-mmc1.xlsx) | incoming/function/cf26.xlsx | 276409 |

Total assigned payload 703,405 bytes plus limited retries for the same two assets. The host's default urllib HEAD request encountered HTTP 403 on the 2026 workbook. A regular requests HEAD confirmed public access to both listed files. The installed dataset-scout helper is the first transfer route. Use the publisher URL and an ordinary requests client if necessary. Publish the file only after matching length and structural validation. Retain the initial error record.
