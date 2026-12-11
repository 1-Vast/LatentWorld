barcode_mappings_true_annotated.csv
===================================

Annotated form of barcode_mappings_true.csv (hM_d4 screen, batch 5; deposited
barcode counts are GSM8799996_bar_table_full_complete.csv.gz).

Columns
-------
barcode_number    1-96, the MULTI-seq barcode number (row index of the
                  original file).
barcode           "Bar<N>", the form used in the demultiplex calls.
sequenced_after   step2 or step3 - the differentiation step after which cells
                  carrying this barcode were collected and sequenced.
step2_<PATHWAY>   Condition applied during Step 2 (1 day). 1 = stimulated,
                  0 = control. Pathways: TgfB, BMP, Wnt, RA, Fgf, Shh.
step3_<PATHWAY>   Condition applied during Step 3 (2 days), same coding, with
                  one addition:
                    -1 = not applicable. These cells were collected at the END
                         of Step 2, so no Step 3 condition was ever applied.
                         All 15 such barcodes are Bar82-Bar96.
step2_code_6bit   Step 2 condition as a 6-bit string over
                  TgfB, BMP, Wnt, RA, Fgf, Shh in that order.
step2_step3_code_12bit
                  The 12-bit sequential code: the Step 2 string followed by the
                  Step 3 string. "NA" for the 15 step2-collected barcodes,
                  which have no Step 3 half.

Bit order
---------
TgfB, BMP, Wnt, RA, Fgf, Shh - the column order of the original file.

Source: barcode_mappings_true.csv
