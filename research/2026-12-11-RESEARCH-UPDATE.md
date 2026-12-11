# 共享隐空间与预测中点研究进展

**2026-12-11。** 在人源自然分化中，用真实未来训练共享状态、让第二段在训练时接触模型自己预测的中点，均改善了留出培养的开环续推。在连续给药中，删除预测中点保存的暴露记忆会明显损害后段计数预测。真实中点观测可提供额外的供体信息。以上收益来自不同实验条件，同信息直达和共同响应仍是判断共享转移是否有独立价值的基线。

## 开环预测中点

开环只在起点读取观测。模型生成一次中态，随后从同一状态接入后续计划。以下比较的测试切点均未输入实测 RNA 或计数。

| 研究 | 正向结果 | 强基线与证据边界 |
|---|---|---|
| [面向未来读出的共享状态压缩](2026-12-11-predictive-partition/REPORT.md) | 人源内胚层分化中，用实测次日读出选择两个状态类别，48 小时开环 CDF RMSE 从 **0.15049 降到 0.13508**，三个留出培养池均改善 | 同一二类状态的 48 小时直接预测为 **0.08906**，四箱直达为 **0.07508**。正向证据限于表征选择；二类转移尚未优于直达 |
| [用模型自己的预测中点训练第二段](2026-12-11-rollout-supervision/REPORT.md) | 固定状态容量、实测标签总权重及留出划分。三态模型切后真实 D2→D3 变化 RMSE 从 **0.20113 降到 0.19832**，18 位留出供体所在的三个培养池均改善 | 同容量直接法为 **0.19403**。实测 D2 重启的误差 **0.09143→0.09227**，另用 D3 分布口径评分 |
| [从浅层给药迁移到第四和第五剂](2026-12-11-serial-dose-state/REPORT.md) | 加入浅层实测分支监督，两张留出板的后段计数变化 RMSE **0.25999→0.15883**，分支绝对误差 **0.35766→0.10935**。清空预测切点的暴露记忆后，变化 RMSE 升到 **0.33210** | 同分支监督的无记忆法为 **0.29724／0.19029**。清空记忆后分支绝对误差仍为 **0.10935**，所以记忆对计数轨迹的贡献与动作差的校准可分开。该补充检验使用两张深序贯留出板、四个菜单和一个计数读出 |
| [有序群体分布上的动作条件 Flow](2026-12-11-action-conditioned-distribution-flow/REPORT.md) | 三名 CD4⁺ 供体整人加两路线留出，未见刺激路线的方向余弦 **0.035→0.226**，双差 RMSE **0.15491→0.14067** | 同信息高斯核 **0.13735**，零双差 **0.13555**。去掉额外中心化双差损失为 **0.13782**。两臂在刺激后同钟采样，缺少真实刺激前切点 |

## 实测中点更新

实测更新用切点已经获得的数据修改保存状态，再预测之后的真实变化。对照须匹配读入的数据和观测预算。给定真实切点后直接重启，也应与从预测中点续推分别计分。

| 研究 | 开环、实测更新及对照 | 证据边界 |
|---|---|---|
| [Cuomo 人源自然分化](2026-12-11-action-conditioned-distribution-flow/REPORT.md) | D2→D3 变化 RMSE 为开环 **0.21149**、本人更新 **0.16179**、同池换人 **0.18717**。同观测预算和同切点估计的直达为 **0.15755** | 三个培养池均由本人更新更准。可保留供体特异观测更新，本实验只有一种后续自然演化方案 |
| [WM989 第 28 天换药切点](2026-12-11-action-conditioned-distribution-flow/REPORT.md) | 后段变化 RMSE 为只读首药背景 **0.36657**、加入本人 16 个切点 RNA 标记 **0.37496**。配平细胞数后的克隆×后缀双差为本人 **0.40673**、换人 **0.39376** | 单个母培养中的克隆留出，本次标记更新没有通过个人增量检验 |
| [跨抑制剂的中点 RNA FISH](2026-12-11-ap1-branch-memory/REPORT.md) | 独立培养留出时，三基因历史差 RMSE 为共享增益更新 **0.02907**、训练均值 **0.02738**、同预算岭回归 **0.02573** | 六个去重培养来自同一研究，所试正标量更新没有超过强基线 |

## 证据口径

实测前史×后缀差、切点后的变化、终点误差、动作选择须分别解释。保存状态的数值重放支持接口的可执行性，生物学复现仍由独立供体、培养或实验板的实际未来读出决定。同一数据上的多次划分、拆半和复算不增加独立重复数。静态预训练、分支监督及预测中点展开的增益要分别归因。外推到新动作顺序、新时距或新实验平台的范围，以各报告的实测支持为准。

这份汇总覆盖本地 2026-12-11 研究包。下方的完整目录同时保留负结果、机制淘汰和仍在核验的结果。

### Shared latent state

- [静态预训练与真实未来梯度能否共同塑造可复用状态](2026-12-11-end-to-end-pretraining/REPORT.md)
- [哪些状态差可以在下一步前丢弃？](2026-12-11-predictive-partition/REPORT.md)
- [静态图谱和预测中态分别改善了什么](2026-12-11-rollout-supervision/REPORT.md)

### Multistep interventions

- [共享群体分布状态的动作条件转移（阶段进展）](2026-12-11-action-conditioned-distribution-flow/REPORT.md)
- [Which history effects survive a change in the subsequent action?](2026-12-11-ap1-branch-memory/REPORT.md)
- [真实切点能纠正乳腺癌球体的后段分支预测吗？](2026-12-11-branch-closure/REPORT.md)
- [用实测后续分支决定共享中态保留什么](2026-12-11-branch-predictive-flow/REPORT.md)
- [WM989 换药后，同一预测中态能保留多少克隆响应信息？](2026-12-11-clonal-rna-branch-flow/REPORT.md)
- [预测中态展开能否改善真实换药](2026-12-11-drug-rollout-supervision/REPORT.md)
- [相同后续动作下，两段用药史的 RNA 差应怎样传播？](2026-12-11-external-rna-memory/REPORT.md)
- [共享预测状态能否保留真正的前史 × 后段动作交互](2026-12-11-factorial-functional-state/REPORT.md)
- [真实后续分支决定共享中态需要保留哪些差异](2026-12-11-factorial-rna-memory/REPORT.md)
- [共享中态压缩后，还能保留另一种动作的响应吗？](2026-12-11-independent-branch-transfer/REPORT.md)
- [真实后续动作能否选出应保留的个人状态方向？](2026-12-11-observable-branch-state/REPORT.md)
- [共享隐状态能否把观测到的个体反应带到后续干预](2026-12-11-pulse-state-response/REPORT.md)
- [在独立培养中复现的响应，值得占用共享状态吗？](2026-12-11-replicated-transition/REPORT.md)
- [浅层给药训练的共享状态能否预测第四和第五次给药？](2026-12-11-serial-dose-state/REPORT.md)
- [群体组成应该连续改变动作响应吗？](2026-12-11-state-feedback/REPORT.md)

### Time and dynamics

- [物理时钟在未见间隔中是否带来可测收益](2026-12-11-held-duration/REPORT.md)
- [Held recovery durations: provisional results](2026-12-11-held-recovery-generator/REPORT.md)

### 分主题补充研究

- [有时间戳的不配对快照与共享分布状态](shared-hidden-state/2026-12-11-diffusionot-shared-space/REPORT.md)
- [当次培养的实测中点与同供体另一次培养](shared-hidden-state/2026-12-11-aliquot-innovation/REPORT.md)
- [从同一预测中态比较两个实际诱导时机](shared-hidden-state/2026-12-11-diffusionot-shared-space/REWIND_TIMECOURSE_RESULTS.md)
- [序贯给药中的暴露记忆与真实后缀监督](multistep-intervention/2026-12-11-serial-dose-state/REPORT.md)
- [后段动作预测与状态压缩误差归因](shared-hidden-state/2026-12-11-readout-identifiability/REPORT.md)
- [预测隐状态、动作传播和实证边界](information/REPORT.md)

### 第二动作的真实排序与目标冲突

- [CHLA-9 谱系留出、相反首选与实测中点校正](second-action-decisions/2026-12-11-choice-conditioned-state/REPORT.md)
- [球体真实菜单、逐孔核验与多目标遗憾](second-action-decisions/2026-12-11-replicated-menu-state/REPORT.md)

### 共享状态、真实后缀与动作顺序

- [跨培养启动可提前预测的切点残差](shared-hidden-state/2026-12-11-recoverable-cut/REPORT.md)
- [真实信号切换的有限时距景观](information/2026-12-11-landscape-finite-horizon/REPORT.md)
- [培养背景与预测中态的动作分支归因](shared-hidden-state/2026-12-11-conditional-cut-value/REPORT.md)
- [真实阻断的开环与实测切点](shared-hidden-state/2026-12-11-hartmann-blockade/REPORT.md)
- [未见顺序下可保存的七维时间核](time-and-dynamics/2026-12-11-clocked-order-kernel/REPORT.md)
- [有限时距首次到达查询（协议）](information/2026-12-11-landscape-first-entry/PROTOCOL.md) · [留出评分](information/2026-12-11-landscape-first-entry/scores.json) · [独立复算](information/2026-12-11-landscape-first-entry/verification.json)

### 到达、退出与撤去日程

- [有限时距首次到达：正式报告与实测路径](information/2026-12-11-landscape-first-entry/REPORT.md)
- [AU565 的相位年龄与动作条件退出时钟](time-and-dynamics/2026-12-11-competing-phase-clock/REPORT.md)
- [真实日程组合下的驻留阶段和 RNA 记忆](shared-hidden-state/2026-12-11-residence-route/REPORT.md)
- [真实切点年龄留出（协议）](time-and-dynamics/2026-12-11-cut-age-transfer/PROTOCOL.md)

### 2026-12-12 共享推进与真实第二动作

- [预测中态参与训练的开环消融](information/2026-12-12-cut-rollin-flow/REPORT.md)
- [实测响应约束与未见时距](information/2026-12-11-observation-constrained-transition/REPORT.md)
- [多后缀查询保真与真实读出](information/2026-12-11-response-balanced-transition/REPORT.md)
- [Waddington-OT 的切后生成元与未见时距](information/2026-12-11-wot-postcut-generator/REPORT.md)
- [多时距首次到达与命运景观整合](information/2026-12-11-landscape-research-integration/REPORT.md)
- [功能探针与第二动作选择](second-action-decisions/2026-12-11-sibling-probe-state/REPORT.md)
- [真实换药的状态和动作对齐](second-action-decisions/2026-12-11-drug-action-alignment/REPORT.md)
- [实测五标记联合分布的开环证据](shared-hidden-state/2026-12-11-marker-distribution-flow/REPORT.md)
- [真实切点年龄留出结果](time-and-dynamics/2026-12-11-cut-age-transfer/REPORT.md)
- [动作条件记忆（阶段性评分）](information/2026-12-12-conditioned-memory/RAM_RESULTS.csv)
