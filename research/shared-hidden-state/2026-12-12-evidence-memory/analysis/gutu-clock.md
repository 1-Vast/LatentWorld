# Gutu · Which U2OS times and wells are identifiable?

**12 December 2026.** All ten starts per compound have a named treatment well and a matched solvent well. I found no author exclusion among these 20 positions per compound. The earliest arm has **23 strictly earlier frames** under the reported one-based time labels. Late elapsed time is unresolved. I reviewed [Fig. 5d–e and Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11937577/) and the authors' MATLAB source at commit `f4ad05f`. I did not open the experimental workbook or stored MATLAB data. The workbook name, 140 rows and labels 1–140 come from the acquisition team.

## The authoritative well map

The live scripts begin with `Assign Variable` and read named, already-loaded tables. These names and the reported headers agree. No workbook import in those scripts establishes exact file identity. Of the 22 reported columns, the source assigns 20 well labels and reads `Time`. It gives the remaining field no role in the arm mapping. For every row below, suffixes **02 through 11** run in the same order in both columns.

| Author code and table | Treated | Corresponding solvent |
|---|---|---|
| [5FU_ToD_Final.mlx](https://github.com/Granada-Lab/drivers_ToD_drug_sensitivity/blob/f4ad05f3f5175332fd8dabc1b8b1a35fdfe864b8/Fig5/matlab_code/5FU_ToD_Final.mlx) · `CellCount_5FU` | B02–B11 | C02–C11 |
| [Cisplatin_ToD_Final.mlx](https://github.com/Granada-Lab/drivers_ToD_drug_sensitivity/blob/f4ad05f3f5175332fd8dabc1b8b1a35fdfe864b8/Fig5/matlab_code/Cisplatin_ToD_Final.mlx) · `CellCount_Cisplatin` | D02–D11 | E02–E11 |
| [Doxorubicin_sensitivity_Aging.mlx](https://github.com/Granada-Lab/drivers_ToD_drug_sensitivity/blob/f4ad05f3f5175332fd8dabc1b8b1a35fdfe864b8/Fig5/matlab_code/Doxorubicin_sensitivity_Aging.mlx) · `CellCount_Doxo` | F02–F11 | G02–G11 |

The [Python evaluation script](https://github.com/Granada-Lab/drivers_ToD_drug_sensitivity/blob/f4ad05f3f5175332fd8dabc1b8b1a35fdfe864b8/Fig5/exp_drc_time_eval.py#L30-L74) pairs two rows and removes the first entry of each for controls in `041922_Dose_Response.xlsx`. Applying that rule to `271122_ToD_Complete.xlsx` would discard real arms and mislabel solvent wells as repeats. The live scripts assign all solvent columns. Their displayed relative-sensitivity calculation compares treated profiles to the earliest treated profile. A same-number treatment-minus-solvent contrast would be a separate analysis.

## The two clocks

The authors divide the input time by 24 and label the plot in days after reset. For suffixes 02–11 the relative starts are `0, 3, 6, 9, 12, 15, 18, 21, 24, 27` hours. The corresponding onset rows in every script are `24, 27, 30, 33, 36, 39, 42, 45, 48, 51`. The paper places first onset 24 hours after reset. Thus time 1 is nominally one hour after reset, also the authors' earliest normalization reference. There is no recorded time zero in the supplied description. The order of imaging and treatment at the onset frame is unspecified. A common forecast cutoff at row 23 avoids that ambiguity.

**Later timestamps need independent confirmation.** All three scripts construct `Time_0h = [1:75,92:143]` and `Time_3h = [1:70,87:140]`. Those axes skip 16 labels and place the break after source row 98 for the first arm and 96 for the second. Later arms also break after row 96. The earliest vector expects 127 observations starting at row 24, implying 150 source rows. The reported workbook has 140. The code therefore supplies evidence of a discontinuity in the plotting convention only. It cannot establish a missing interval in this release. I found no explicit missing-value filter in these scripts. Their later sensitivity summaries include smoothing and fixed offsets. Neither these summaries nor reconstructed late timestamps should serve as measured targets.

## Comparison with Ector

Use a common absolute endpoint at nominal hour 72 or 96 after reset within Gutu. A 15-hour delay pairs relative starts `0/15, 3/18, 6/21, 9/24, 12/27` without reusing arms. The [Ector comparison](ector-roles.md) has batch-specific early-to-late intervals and a different clock origin. Align by elapsed time from the early alternative when comparing studies. Keep outcomes separate. Breast counts and U2OS confluence differ, and only some compounds overlap. Normalize using available pre-cut observations only. Solvent outcomes and later starts' onset counts are future observations. The paper reports one live-imaging experiment with technical replication. Neither image fields nor the ten onset groups supply independent cultures. This supports a descriptive delay test within one U2OS run.
