# E05 grouped sci-Plex3 response training

**Status `PARTIAL`.** Retrospective GPU training on measured treatment endpoints improved the disjoint-vehicle response RMSE of the jointly trained head in both held-out replicate blocks. The endpoint-direct model gave the smallest absolute endpoint RMSE. A separate frozen-encoder readout failed to improve over exposure-matched static adaptation, and the response head lost to the metadata Ridge with the same observed vehicle input in all three cell-line holdouts. This supports condition-response fitting for this assay and leaves a transferable response representation unestablished.

## Assessment unit and protocol

The frozen archive contained 799,317 nuclei. We verified raw-to-cache identities and matched 4,888 treatment wells containing 745,217 nuclei to 104 distinct vehicle wells containing 17,578 nuclei on 52 plates. We excluded 36,522 nuclei without usable well or exposure metadata. Each plate contributed two physical vehicle wells. For each treatment well, the experiment used one vehicle well as input and the other to form the difference target, then reversed their roles. The two orientations share the endpoint and remain in one partition. The absolute target is the observed treatment well mean. All targets and metrics use the 2,047 observed Ensembl genes in mean per-cell `log1p(CP10k)` units.

The two primary folds held out `rep1` or `rep2` as complete blocks, with 26 plates, 52 vehicle wells and 2,444 treated wells on each side. The exact line, compound, recorded dose and duration had a counterpart in the training replicate for every held treatment. The 24 h exploratory holdouts leave out all 16 plates and 1,504 treated wells from one cell line, with both replicates contributing to the training and test sides on disjoint plates. The 72 h stratum appears only for A549. One study and two reported replicate blocks support descriptive paired comparisons. The authors pooled hashed nuclei before sequencing, and the archived metadata leaves upstream culture and cross-replicate sequencing/library links unresolved. [GEO sample GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378) · [Srivatsan et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/)

The 64-dimensional encoder reused E04's masked architecture and the exact ordered gene axis. The warm variants start from the 5,000-update Tabula Sapiens checkpoint, trained on 818,188 cells. During D1 adaptation, the observation-only, real-response, common-supervision and endpoint-direct warm controls consumed the same split-specific wells with the same random observation schedule and 600 updates of 128 examples. The static-only update omits response-gradient computation. The endpoint and difference targets are genuinely different physical observations in each orientation. In the residual head the predicted absolute endpoint equals the measured vehicle input plus the neural difference. Both training losses constrain this single prediction. The direct head uses a training mean anchor and the same conditional architecture, and obtains its difference prediction by subtracting the vehicle input. This experiment tests residual parameterization with an observed reference. Separate learned WAVE basal and response branches and a probabilistic state remain outside this comparison.

When fitting the common-supervision control, each training target is a plate-excluded empirical mean at the matching condition level available on other training plates. The evaluation common endpoint is the same condition mean learned on the training replicate. The common-reference baseline adds the empirical training difference to the test vehicle measurement. In the held-line folds, both empirical control methods back off to the other cell lines for the same action, dose and time. The simple metadata Ridge estimates the difference from recorded conditions, with the observed reference serving as the endpoint offset. Every encoder is evaluated with the same independent-parameter Ridge fitting procedure on frozen train encodings and condition covariates. That reader reuses the training data from its fold, so the independence is in fitting and parameters.

**B3 true wrong-reference control `DATA_BLOCKED` in the primary folds.** Each line/action/dose/time stratum has exactly one treated outcome inside the training replicate. Reversing the vehicle-well roles leaves the treatment outcome unchanged. In the held-line folds two replicates provide condition matches, but each 24 h plate maps to two different replicate plates with 47 keys per mapping, and preserving whole-plate or whole-culture exchangeability was unverified. We therefore retain the empirical common-supervision comparison and leave equivalent real-label permutation unresolved.

## Held-replicate results

The first two columns pool squared error equally across the two held replicate folds and, for trained models, three seeds per fold. The third averages the fold and seed RMSEs for contrasts between two lines at the same condition within the same held replicate. It first averages the two vehicle orientations within each physical well. Lower RMSE is better.

| Predictor | Absolute endpoint RMSE | Disjoint-vehicle difference RMSE | Matched cross-line contrast RMSE |
| --- | ---: | ---: | ---: |
| Training-only exact-condition mean | 0.11722 | 0.13246 | 0.17547 |
| Training-only common response plus held vehicle | 0.13246 | 0.13246 | 0.17547 |
| Persistence from held vehicle | 0.12036 | 0.12036 | 0.14425 |
| Metadata Ridge with observed vehicle offset | 0.11729 | 0.11729 | 0.14442 |
| Endpoint-direct neural head | **0.09908** | 0.13266 | **0.12921** |
| B4 plate-excluded common-supervision neural head | 0.11926 | 0.11929 | 0.15423 |
| B5 random-initialized real-response neural head | 0.11391 | 0.11511 | 0.14048 |
| B2 warm real-response neural head | 0.11255 | **0.11337** | 0.13940 |
| B0 D0 only, frozen Ridge reader | 0.11836 | 0.11859 | 0.14537 |
| B1 D0 and same-well static adaptation, frozen Ridge reader | 0.11795 | 0.11810 | 0.14506 |
| B2 D0 and real-response adaptation, frozen Ridge reader | 0.11832 | 0.11865 | 0.14513 |
| B4 D0 and common-supervision adaptation, frozen Ridge reader | 0.11813 | 0.11827 | 0.14504 |

B2 versus B4 improves disjoint-vehicle difference RMSE in both held replicates, from 0.12179 to 0.11602 in `rep1` and 0.11674 to 0.11065 in `rep2`. The B2 head's mean direction cosine was 0.152, compared with 0.172 for the training-only exact-condition mean response. Neither the separate Ridge reader nor the direction comparison supports a general improvement in state-conditioned response information. The folds' two separate vehicle well means differ by 0.09461 and 0.08632 log units RMS per entry in `rep1` and `rep2`, as recorded in `summary.json`. Both tests are within observed compound/dose/time support. The modest B2/B5 improvement includes the difference between fixed atlas-scale normalization in the warm encoder and train-well scaling in the scratch encoder.

## Background and scale

The trained warm response head showed an advantage over the scratch head in all three held-line fits. The same-information metadata Ridge was stronger in each held line. The frozen B2 reader also lost to B1 static adaptation in each line, including in disjoint-reference scoring. Each held-line comparison uses seed 19 and measured reference wells of the new line. The strongest comparator does not require a representation trained on that line.

| Held-out line at 24 h | B2 head endpoint / difference | B4 head endpoint / difference | Metadata Ridge endpoint / difference |
| --- | ---: | ---: | ---: |
| A549 | 0.13929 / 0.13985 | 0.13943 / 0.13936 | 0.13094 / 0.13094 |
| K562 | 0.13217 / 0.13265 | 0.12752 / 0.12751 | 0.11843 / 0.11843 |
| MCF7 | 0.11918 / 0.11976 | 0.11161 / 0.11146 | 0.10391 / 0.10391 |

A fixed-600-update, one-seed scale check on the full `rep1` test set improved from 0.12570 / 0.12605 to 0.11686 / 0.11743 and 0.11525 / 0.11598 as the number of training wells increased from 470 to 1,974 and 2,444. This changes training condition coverage as well as physical group count. The full-data fit at 1,800 updates gave 0.11743 / 0.11842 against 0.11525 / 0.11598 at 600 updates for the same seed and fold, despite a lower sampled training loss. This comparison uses a common test partition, and the 1,800-update result remains a development sensitivity.

## Verification and transfer

All main GPU training and scoring jobs reported exit status zero. Every primary 600-update fit that uses labels saw all 2,444 unique training endpoints and the 4,888 orientations. Its training pool contains 2,496 observed physical wells. The saved GPU step-600 warm B2 checkpoint was replayed on `hold_rep1`, seed 19, reproducing all four endpoint and difference arrays for the learned head and the frozen readout exactly. The scorer verified the held well identities, separate vehicle wells, observed gene mask and the squared-error decomposition; it retained 3,095 group summaries and 21,620 compound summaries for the main run.

The warm B0, B1, B2 and B4 encoders export E04-compatible state dictionaries under `results/warm/hold_*/<arm>-s<seed>/encoder.pt`. The 64-dimensional state can initialize a separately trained D2 readout or transition with an identical gene axis and fixed target-label budget. No longitudinal predecessor or matched start/reference/treated triangle was established for this assay. The controls here are measured contemporaneously with the endpoints, so direct identification of a true-time transition or reference-factorization remains unavailable. The benchmark holds a physical replicate and available wells out from training within one historically examined assay and uses no sealed out-of-study confirmation panel.

The source and evaluation commands are in [RUNBOOK.md](RUNBOOK.md). [summary.json](summary.json), [per-fold and physical-group metrics](results/score/by_fold_group.csv), [compound metrics](results/score/by_action.csv), [scale results](results/score-scale/overall.json) and [checkpoint replay](results/replay/verification.json) contain the evidence. Model checkpoints, per-well predictions and raw data remain on the authorized server at `/root/autodl-tmp/lw_state_007/20261208/e05` and the input paths in the runbook.


