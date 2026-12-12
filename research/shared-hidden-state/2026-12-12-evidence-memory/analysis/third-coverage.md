# Can two events predict a third?

**Best complete schedule holdout** — U2OS RelA at 0, 12 and 24 minutes, under a one-parameter restriction. **Best matched history comparison** — Harton at hour 11. **Best observed pair grid** — the 2025 MCF-7 p53 panel, which lacks a third event. None supplies both an unrestricted rank-complete single/pair grid and the eight matched subset outcomes needed to measure the pure third-order contrast. No panel reverses two different event identities at fixed clocks.

This is a clock audit of the [input reader](../pulse_inputs.py), [arm metadata](../evidence/pulse_roles.json), [RelA schedules](../pulse_test.py) and [earlier usage](../evidence/pulse-plan.md). The counts below come from those schedules. No measurement arrays were opened. Prior RelA analyses have already used these outcomes. The proposed holdout is for a new fit and cannot be called an untouched external discovery.

## Primary test with all three-event groups withheld

Use the mean measured RelA fold change less the same-clock negative control. Assume a common zero-centered preparation and stationary response. Let \(h_L(r)=C F_L(r)b\) be the response to one pulse of width \(L\) at lag \(r\). Label the two-pulse arms by the **second onset** \(s\), with response \(y_s\). All four have width 3 min. Their off gaps of 5, 10, 15, 20 min give \(s=8,13,18,23\). RelA is observed every four minutes through 180. The four positive post-second lag grids start at 4, 3, 2, 1 min respectively, stepping by four, with 43, 42, 41, 40 observations. They share no relative lag.

1. Recover \(h_3(r)\) from arms with \(s>r\). For \(r=4,8,12,16,20\) there are 4, 3, 3, 2, 1 eligible conditions. Drop the \(s=8\) arm even at 4 min for a separate reference. Weight arms equally. The later arms' **post-second** readings are unnecessary.
2. For \(u=4,8,12\) use the three measured pair excesses
   \[
   p(u)=y_8(8+u)-h_3(8+u)-h_3(u).
   \]
   Under the **testable restriction** \(M=\alpha bC\), a held pre-onset state sets the forcing for the entire pulse. Then \(p(u)=\alpha h_3(u)h_3(8)\) for arbitrary free-flow rank. Fit one common slope through zero on those three equations. Check their held-one-lag residuals and whether the slope is supported relative to pre-second arm disagreement. If the denominator is weak or the slope changes sign across admissible references, report weak identification.
3. Use \(h=h_2\) from the measured single 2-min arm. Transfer the same \(\alpha\) across widths. Put \(a=\alpha h(12)\), \(c=\alpha h(24)\). Predict the **entirely held** three-pulse arm with 10-min off gaps. For \(u=4,8,\ldots,156\) the 39 strict post-third predictions are
   \[
   \widehat y(24+u)=h(24+u)+(1+a)h(12+u)+(1+a+c+a^2)h(u).
   \]
   Every lag is observed on the single arm. Freeze the full trajectory before revealing even the first two responses of the target arm. At 16 and 20 min check the separate prediction \(h(12+u)+(1+a)h(u)\), \(u=4,8\). Failure here already challenges width transfer. Retain this failure when reporting the third-event score.

Compare no interaction, identical lower orders with only \(a^2 h(u)\) removed, omission of the first-to-third term \(c h(u)\), and direct input convolution trained with the same censoring. Report paired signed residuals and trajectory RMSE per arm. The full versus pair-only comparison tests the imposed continuation rule. The third-order term is aligned with the single-event waveform, so a free third gain could mimic it. There is one primary arm with 16 cells, no batch key and 39 correlated frames. Only the no-input, initial-single and full-triple schedules are present at the required onsets and width. The other five event subsets cannot be replaced by fitted predictions to infer a causal three-way effect.

**Optional overidentification.** Under the same rectangular forcing model let \(K\) be the measured continuous-input response. Then \(h_3(r)=K(r)-K(r+12)+h_{15}(r+12)\) at \(r=4,8,\ldots,168\), since \(h_{15}(r+12)=K(r+12)-K(r-3)\). First check agreement with the five direct pre-second anchors. This gives up to 40 pair lags at \(s=8\), all from lower-count arms. It introduces a long-duration assumption. Keep this sensitivity separate.

The other three-pulse arms have onset spacings \(e=7,17\), with third events at 14 and 34 min. Their 42 and 37 strict later frames need single responses on shifted clocks. The four-pulse arm has width 1.5 and spacing 6.5. Only 16 min lies strictly between its third and fourth onsets. Report any estimates there as interpolation or extrapolation.

## Coverage of the general kernel

For equal widths and \(R(t)=\exp(At)\), after release \(F_L(t)=R(t)B_L\) where \(B_L=\int_0^L R(-v)\,dv\). Thus \(b_L=B_L b\), \(M_L=B_L M\) give the point-event algebra on post-release clocks. Changing widths changes these operators. See the [rank and hidden-direction conditions](return-kernel.md). If relaxing the complete-arm holdout, the U2OS two-minute triples provide **pre-third** pair lags of \(\{1,5\},\{4,8\},\{3,7,11,15\}\) for \(e=7,12,17\), respectively. Only the middle column aligns with the single curve. A \(2\times1\) Hankel block supports at most rank one. This weaker experiment trains on the target prefix.

| Panel | Positive lag support without third labels | Defensible test |
|---|---|---|
| [MCF-7, 2025](three-leg-scout.md) | 96 frames at 10 min. Nine p53 onset delays \(S=3:0.5:7\) h. The common \(T\) is 1 through 53 ticks. For \(H_d\) with all \(d\in S\), 1 through 11 ticks survive, giving an \(11\times9\) block. The separate p21 delays 4 and 5.5 h give 62 common ticks and 29 for all shifts. | Hold out whole delays to test pair interpolation and rank. A single-event trace includes any untreated drift. Pair differences across delays cancel common lag-specific drift. The local inputs have no verified third-event series. |
| [Harton, 2019](three-leg-scout.md) | 20-min sampling. Natural, low frequency, high frequency and long duration have 16, 32, 13, 32 strict pair frames and 17, 33, 14, 33 pre-second frames including zero. Only natural and low share the same first width of 3 h. Their pair lags differ by half a frame. | Use CDKN1A and MDM2 separately. Geminin supplies the two matched schedules and high frequency only. No independent culture IDs. |
| [Heltberg, 2026](recurrent-validation.md) | 300 frames at 10 min. Periods \(P=2.5,4,5.5,7,11\) h. For a first onset at zero the strict pair windows contain 14, 23, 32, 41, 65 frames. With ambiguous zero or half-period phase, censor at \(t<2P\). | Under either phase \(1.5P<t<2P\) has exactly two events and \(2.5P<t<3P\) exactly three, with 7, 11, 16, 20, 32 frames per corresponding window. Pulse width changes with period. Score both phases without selecting from outcomes. |

## Matched history and leakage controls

Harton natural has onsets 0, 5.5, 11 h and low frequency has 0, 11 h. Compare their difference on \(11<t<16.5\), 16 frames before a fourth event. Shared first, shared last and their joint pair term cancel under the common-response assumptions. The extra middle response and both adjacent pair terms remain alongside the triple term. Test the pre-5.5 h difference as a placebo. Exclude both arms from 11 h onward in the strict version. The low-frequency arm identifies the first response only through 10 h 40 min. Fit its smooth single response using pre-second frames only. Use the 16 natural pair frames to fit residuals, accounting for the half-frame shift. The extra middle-to-readout tail after 11 h requires extrapolating the pair response.

For a larger model use a small fixed stable exponential or damped-oscillator basis with analytic width integration. Fit the single kernel from genuinely single histories, then fit the pair residual after subtracting both single contributions. When tails are unavailable, fit their sum jointly on censored prefixes and label the decomposition model-dependent. Select rank and penalty only within lower-order supports. Intervals after event two still contain event one. A delayed input cannot turn those intervals into independent single responses.

Apply all masks before normalization, smoothing, missingness selection or tuning. Replace every forbidden suffix by arbitrary values and require unchanged predictions. Removing the third input must leave the earlier forecast identical. Compare spurious arm separations before divergence, shifts of one frame in the declared clocks, and a matched direct schedule predictor. Keep conclusions at the level of measured reporter forecasts.
