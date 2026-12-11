# Held recovery durations: provisional results

[2026-12-11 research overview](../2026-12-11-RESEARCH-UPDATE.md)

This record summarizes locally available scores and protocols. Review of recovery-duration generalization is ongoing.

Among 108 complete treatment rectangles, 14 have opposite mean history contrasts across the two suffix actions. The early and late measurements come from different destructive wells in one MDA-MB-231 background. Assay readings are technical replicates.

| Model | Information at cut | Future-change RMSE | Double-difference RMSE |
|---|---|---:|---:|
| Direct baseline | Open loop | 0.26518 | 0.18658 |
| Shared affine generator | Open loop | 0.32635 | 0.35201 |
| State-dependent generator | Open loop | 0.34718 | 0.35266 |
| Direct baseline | Measured cut | 0.16568 | 0.18818 |
| Shared affine generator | Measured cut | 0.28233 | 0.34673 |
| State-dependent generator | Measured cut | 0.29305 | 0.35513 |

The zero-double-difference RMSE is 0.35293. The measured cut improves the affine generator on future change, while the matched direct baseline is more accurate. [Design and limits](PROTOCOL.md)
