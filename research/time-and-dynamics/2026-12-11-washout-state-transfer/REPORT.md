# The first hour of RNA recovery does not identify a transferable six-hour flow

The first measured hour of U2OS washout points away from the change observed between hours 1 and 6. A constant coupled RNA flow calibrated on that first hour estimates hour-6 expression less accurately than carrying the available state. This ordering is consistent across all three independently harvested late cultures and remains after substituting the measured hour-1 state. [Public GEO samples](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE342354) · [Design fixed before scoring](PROTOCOL.md)

## Physical time and shared transition

Twelve biological cultures provide an untreated reference and distinct samples at removal, hour 1, and hour 6, with three at each sampling point. The two treatment-history states are different cultures; the assay supports a population comparison. All three hour-6 cultures stay outside fitting and gene selection. Twenty-seven combinations rotate the three early groups' held cultures. Report the three distinct late cultures and three distinct hour-1 cultures separately; the combinations share these units. Of 61,839 author gene IDs, the 2,048 most abundant in each fold's training groups determine that fold's score. The transcriptome normalization uses each library's own total.

Use the plane of the two early mean deviations from the untreated reference. The fitted coupled generator rotates by the observed first-hour angle and multiplies deviations by the fitted first-hour norm ratio. It applies the same physical clock throughout. A contractive version clips the norm ratio at 1. Across the training folds, the unconstrained first-hour ratios are 1.552–2.457, the angle is 0.809–1.097 radians, and the cosine between the first-hour and held late population changes is **−0.326 to −0.169**. The replay compares one six-hour advance with a saved hour-1 forecast advanced another five hours. The maximum numerical difference is **1.28×10⁻¹³**. [Code](washout.py) · [Sample manifest and fold scores](scores.json)

| Transition | 6 h endpoint, open loop | 6 h endpoint, measured update | 1→6 h change, open loop | 1→6 h change, measured update |
|---|---:|---:|---:|---:|
| Carry available state | 0.12607 | **0.12038** | **0.11577** | **0.11577** |
| Untreated reference | **0.12456** | 0.12456 | **0.11577** | 0.12011 |
| Direct extrapolation of the measured early slope | 0.42669 | 0.41090 | 0.40957 | 0.40957 |
| Contractive scalar generator | 0.12607 | **0.12038** | **0.11577** | **0.11577** |
| Contractive rotation and scalar generator | 0.13379 | 0.15956 | 0.12217 | 0.15611 |
| Unrestricted scalar generator | 7.07619 | 4.78693 | 7.00971 | 4.78681 |
| Unrestricted rotation and scalar generator | 7.09491 | 4.83518 | 7.06096 | 4.83507 |

The clipped scalar rate equals the identity in every fold. Applying the fitted rotation to an accurate hour-1 observation increases error in the post-cut change for each of the three hour-1 cultures. Simply carrying the measured cut improves the hour-6 endpoint for two of the three hour-6 cultures, while it still predicts zero change. The independent verifier reconstructs both outcome scores from the saved forecasts and groups them by the actual culture identifiers. [Culture-level verification](verification.json)

## Mechanism decision

Drop the constant rotation and the uncapped rate fitted from one early interval as defaults for washout extrapolation. A bounded flow still needs real late intervals to constrain the direction of change. The qualitative direction reversal also appeared in an independent sustained-therapy RNA study at a very different timescale. Here, the protocol contains a single measured washout course and gives no comparative score for an alternate action, treated continuation, or a cell-specific path. [Independent sustained-therapy study](../2026-12-11-sustained-rna-flow/REPORT.md) · [Reproduction command](RUN.md) · [Source and output hashes](fitted.sha256)
