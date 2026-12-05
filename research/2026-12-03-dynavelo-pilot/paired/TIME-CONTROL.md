# Fixed-weight clock intervention

This follow-up was specified after the main study scores, before computing the clock contrasts. Keep the paired model, the individual Gaussian root posterior means, all observed source features entering those root encoders, the field, readout and the planned 48-hour interval fixed. Change only the integration time used to place the source on the learned trajectory.

Compare the clock inferred from observed paired inputs with three controlled substitutes. For a constant time, use the arithmetic mean of the paired model's predicted times over training nuclei. For the RNA clock, use each source nucleus's own RNA and average the same trained clock over 96 training motifs independently of the recipient, equally distributed over the three training preparations. For the known collection day, supply the fixed training anchors of 0.20 (D2) and 0.60 (D4). This last comparator has additional stage information. The original fixed 0.40 test remains in the original record. No parameters are refit and the new scores do not select a model. Keep each D6 collection and all initializations visible.

## RNA-only deployment

In a second follow-up, compare three models that all receive only source RNA at deployment. Reuse the frozen RNA-only arm. For paired auxiliary training, mask the entire motif input for half of training cells while still predicting the motif target. At deployment zero the motif input for every cell. Fit the same scheme with motif permuted within each training collection as the specificity control. Fix all three arms to the original seeds, cell draws and 360 updates. Score the same readout genes and biological specimens. This is a matched auxiliary-training test in the small pilot; there is no large-scale pretraining.

## Common root

With each paired model's clock prediction and all weights fixed, substitute the average of its two concatenated Gaussian root means over training nuclei for each held nucleus's inferred root. Use the same forward solver and both endpoints. This post-main diagnostic asks whether a source-specific root helps the forecast; a benefit cannot establish that the inferred roots are physically correct.
