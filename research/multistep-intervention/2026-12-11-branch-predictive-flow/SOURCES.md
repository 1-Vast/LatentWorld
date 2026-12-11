# 共同前缀与真实后续动作的测量依据

2026-12-11 核对作者来源、项目整理代码与既有远程文件指纹。双主面板分别回答两个问题。CHLA-9 可检验由上一阶段 RNA 推到恢复期的群体状态，是否保留同一培养分样后对不同药物的功能响应差。MCF10A 的 EKAR 可检验从相同刺激史预测出的信号状态，是否能在继续 EGF 与加入 MEK 抑制剂两条实际处理路线下续推。这两项都已在历史项目中评分，新的机制比较沿用原来源的独立单位。[CHLA-9 既往报告](../2026-12-10-lineage-action-transfer/REPORT.md) · [EKAR 既往报告](../2026-12-10-ekar-branch/REPORT.md)

## 实测支持矩阵

| 来源 | 开环起点 | 可作观测更新或重启的切点 | 有测量的后缀 | 可独立留出的单位及限制 |
|---|---|---|---|---|
| CHLA-9，GSE325674 | 上一恢复阶段同谱系 bulk RNA；第一阶段用共同 WT 亲本 RNA | 当前阶段洗脱和恢复后，从同一培养分样测得的 bulk RNA | 48 个单药固定数值浓度各有技术三重复功能读数；部分谱系另有下一轮演化 RNA | 同一亲本的 7 条演化谱系。每条谱系跨阶段重复出现，每个药筛分支均无对应药后 RNA。 |
| MCF10A，EKAR | EGF 刺激后的本人单细胞 FRET 历史 | MEKi 前的本人 FRET，最晚零基第 148 帧 | 持续 EGF 或加 MEKi，两臂均有人体细胞的后续 4 h 信号，终末有 8 个核蛋白 | 3 个实验日，留整日。一个物理孔只执行一种后缀，真实动作差来自不同孔；单细胞的另一条路径只能由模型预测。 |
| A375，GSE306207，支持性对照 | DMSO 群体 RNA，采样时长和同瓶分样未登记 | 首药 72 h 结束时的 bulk RNA | 撤药 72 h、换药 72 h，各有 RNA 终点 | 1 个亲本、2 个作者编号；各组独立培养关系未明。只有 1 个首段和 1 对后缀。 |

[CHLA-9 作者取样记录](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9610460) · [Ram 等实验与信号测定](https://doi.org/10.1038/s41467-025-58348-7) · [A375 作者 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306207)

## CHLA-9 的计分单位、时钟和字段

作者对七条平行演化谱系 R1–R7 依次施加五轮交替的 VDC、EC。每个阶段洗脱后培养至规定汇合度，再分样测表达和功能药筛。阶段标签给出相对顺序，各谱系的实际恢复时长及逐孔日历时刻未知。处理类别与阶段奇偶绑定。R8–R10 是控制谱系。每药取十阶段均有记录的最小共同数值浓度；药名、浓度、谱系、阶段、技术重复共同标识一个筛选读数。归一化的同一技术重复内，各药会共享对照孔，从不同药孔返回的信号可含共同测量误差。[作者数据与处理代码](https://github.com/kxlinr/ews-signatures/tree/cf3339178d4cae794a6603638d886bdce3169915) · [源文件核对](../2026-12-10-lineage-action-transfer/source_audit.json) · [技术重复审计](../2026-12-10-lineage-action-transfer/UPDATE.md)

73 份 RNA 库用明确的基因符号映射到正式 2,048 轴，2,033 轴各库均有测量。70 条候选中有 34 条缺本段或紧邻上段 RNA，余下 **36 条**均有完整 48×3 药筛。按 VDC1、EC1 至 VDC5、EC5 的顺序，各阶段边数为 **6、0、0、6、7、6、4、4、2、1**。同阶段需要两条留出谱系时，35 张菜单可在原双留出中评分；只允许更早周期训练时为 23 张。同一菜单在多折中会重复。可核算的谱系特异分支差是同阶段两个谱系各自“药物 A 减 B”的差，48 个动作对应 1,128 个复用相同读数的无序对。按谱系和阶段汇总能保留实际实验单位。[旧划分、逐阶段样本数及双差实测结果](../2026-12-10-lineage-action-transfer/REPORT.md) · [逐库基因审核](../2026-12-10-lineage-action-transfer/vocab_audit.json)

登记的远程文件为 `/root/autodl-tmp/lcw_lineage_action_transfer_20261210/run/populations.npz`，SHA-256 为 `c5b9fbabf03319de8c3ab57a631fcd17eb89e4109c60c335e88b7ab3aab88365`。下表按实际写档代码列键。[远程 SHA 回执](../2026-12-10-lineage-action-transfer/remote_artifacts.json) · [原表到 NPZ 的转换](../2026-12-10-lineage-action-transfer/transfer.py)

| NPZ 键 | 数据映射 |
|---|---|
| `lineage,phase,start,mid` | 各长度 36。谱系 1–7，阶段 0–9，后两者是 `samples` 的行号。首段共同亲本标识为 `wt.0`。 |
| `samples,rna,genes,symbols,observed` | 按样本索引 73×2,048 的 log1p(CP10k) RNA。实测布尔轴 `observed` 应用于比较；其余 15 维的存储零是缺测占位。 |
| `static_z,static_mean,static_scale,static_projection,static_pc_sd` | 各样本原生静态八维与固定变换。原生编码预训练与静态投影来自 Tabula；八维基底使用其 19 位训练供体、2,080 个训练袋。开环源可读 `static_z[start]`，实测重启可读 `static_z[mid]`。 |
| `action_id,action_concentration,replicates` | 前两者按同一动作轴排列，最后者为 [边,药物,技术重复] = [36,48,3] 的作者归一化功能值。只有明确允许的已返回兄弟孔观测可进入切点更新。 |

原始组装从 `all_raw_counts.rds` 读取 `sample_id,gene_symbol,raw_count_avg`，从十份 `{stage}_cs_processed.rds` 读取 `ev_rep,drug,dose_conc,tech_rep,value_norm`。原模型已经检验开环、同阶段交换增量、实测 RNA 重启、强直达、后缀面板之间的方向迁移与兄弟孔更新。训练与测试重复使用这些谱系上的既有资料，不能据此称为新外源发现。[先前跨药物面板试验](../2026-12-10-lineage-action-transfer/SUFFIX_PROTOCOL.md) · [先前同培养更新](../2026-12-10-lineage-action-transfer/UPDATE.md)

**新机复建。** 执行方检查发现 CHLA 与 EKAR 原登记面板在新机上均缺失。CHLA 复建可直接用服务器现存的 `/root/autodl-tmp/lcw_stage2_direction100_20261204/raw/es/` 中的 11 个原 RDS，以及 `lcw_rna_pretrain_dynamics_20261210/joint/static.npz`、`lcw_state_law.6orkOt2q/tabula-parent.pt` 和 `lcw_corpora_20261204/catalog/genes.tsv`。每个相对目录均以 `/root/autodl-tmp/` 为根。以下命令从本包源码目录执行，并给出原版 `transfer.py` 的真实文件位置。运行环境需要 PyTorch、NumPy、pandas、pyreadr 及原生模型 Python 包。入口调用上轮原始读表函数和冻结编码，同时生成 `populations.npz` 与 `populations.rebuild.json`。后者记录恢复文件与历史 SHA 及是否字节一致。[复建入口](rebuild_chla.py) · [作者原始文件及发布指纹](../../midpoint-state/2026-12-04-stage2-direction100/sarcoma_sources.json)

历史 `joint/static.npz` 的 SHA-256 为 `1ce6a0f4498eabf7df146d16ee431b11448364935acd2d6d5b5c0df10e26be03`；执行方核得新机冻结父权重重建库为 `9749ab5b35e2077620454605599344fa81a816315eee457962584ef78bc46ec8`。生成代码在所有袋中按原顺序、不抽样提取 24 维编码，静态库与父权重中的原始归档哈希相同才编码。历史记录的父权重 SHA 以 `3eb4008e` 开头，原始库 SHA 以 `5d789afa` 开头。新入口将两个 bank 指纹分别登记，同时检测 2,080／32／16 个训练／验证／测试袋和 19 位训练供体。训练袋标签按原始行序连接后的 SHA 必须与历史独立回执中的 `dced570cc45ed9a67bc0637af220545d2c4876f7eddb9253d813503e35534fb6` 相同。可用原始 Tabula 目录时，所有行的供体、袋、分组与拆分身份再逐项核对。历史核验曾对每训练供体首末袋核算 38 个向量；先前跨机器核对的是下游汇总和新机自身的预测。与历史 bank 的全部数值是否一致并未由此证实，当前 CHLA 输出身份以新回执为准。[静态库生成](../../shared-hidden-state/2026-12-10-rna-pretrain-dynamics/joint_state.py) · [历史训练袋身份](../../shared-hidden-state/2026-12-10-rna-pretrain-dynamics/joint_verification.json) · [跨机器核验范围](../../shared-hidden-state/2026-12-10-future-calibrated-update/replay_comparison.json)

```bash
D=/root/autodl-tmp
export PYTHONPATH="$D/lcw_stage1b_twenty_20261210/native${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
/root/miniconda3/bin/python -B rebuild_chla.py \
  --legacy ../2026-12-10-lineage-action-transfer/transfer.py \
  --out "$D/lcw_lineage_action_transfer_20261210/run/populations.npz"
```

## EKAR 的跨日分支与帧映射

Figshare 27047617 v1 的 `SupplementaryData1/df_tx_MCF10A.xlsx`、`df_erk_MCF10A.xlsx`、`df_ETGs_MCF10A.xlsx` 以相同原始行号连接处理、190 帧 FRET 与终末蛋白。3 h 加 EGF，15 h 延续既有刺激或加入 100 nM MEK 抑制剂 PD0325901。初版固定 10 ng/ml EGF，1 ng/ml 是同研究、同三个实验日的剂量迁移。每 6 分钟一帧，原协议零基 `event=29,start=49,cut=149,horizon=188,stride=5`；20 个半小时块把起始状态推至切点，后续 8 块至第 188 帧（含）。实测切点更新可用第 148 帧或更早。第 149 帧与加药时刻的先后缺乏亚帧记录。[作者论文](https://doi.org/10.1038/s41467-025-58348-7) · [原始数据与版本](https://doi.org/10.6084/m9.figshare.27047617.v1) · [时间窗协议](../2026-12-10-ekar-branch/PROTOCOL.md)

| 实验日编号 | 10 ng/ml 继续，孔／完整轨迹 | 10 ng/ml 加抑制，孔／完整轨迹 | 1 ng/ml 继续，孔／完整轨迹 | 1 ng/ml 加抑制，孔／完整轨迹 |
|---|---:|---:|---:|---:|
| 1 | 4／1,012 | 1／275 | 4／1,282 | 1／395 |
| 2 | 4／1,148 | 1／321 | 4／1,336 | 1／315 |
| 3 | 3／699 | 2／552 | 3／778 | 2／495 |

表中计数从各剂量历史 `coverage` 逐孔加总，以原半小时块全部有限为“完整”。两个剂量原始配准细胞数分别为 4,144 和 4,759，完整者分别为 4,007 和 4,601。每个剂量 15 孔。实验日是跨日推断的单位；同日不同孔、不同细胞和多个后段帧增加该日测量精度。抑制减继续的观测差先在同日每臂按孔汇总。分支在同一预测切点上可以各算一次，同一细胞仅能对实际接受的处理计事实误差。[10 ng/ml 逐孔覆盖](../2026-12-10-ekar-branch/summary.json) · [1 ng/ml 逐孔覆盖](../2026-12-10-ekar-branch/transfer_summary.json)

两个文件登记于 `/root/autodl-tmp/lcw_ekar_20261210/panel/`。两者均有 `y[N,190],plate,well,arm,source_row,proteins[N,8],protein_names`。原表列名 `Replicate` 导出为 `plate`，字符串 1、2、3 给出三个实验日；这个归档没有 `date` 键。`well` 须与 `plate` 联合使用，`arm` 为 `continue` 或 `inhibit`，`source_row` 是保留表头计数的 Excel 原始行号。剂量属于文件级属性。终末蛋白只在固定后测得。作者发布表的 ERK 标定涉及同板未来对照，预处理以 `1/(1+E)` 逆变换后，仅取同板 Imaging Media 对照头 28 帧的中位数和四分位距消去共同仿射标量。发布轨迹本身的全段追踪、固定染色配准和上游缺帧规则仍限制预测结论。[准备脚本](../2026-12-10-ekar-branch/prepare.py) · [工作簿与参考孔哈希](../2026-12-10-ekar-branch/source.json)

| 文件 | 既有远程 SHA-256 |
|---|---|
| `dose10.npz` | `033fc5ea74061ccc6c1da49d7bcfe14b4f295b557223c814fb083a034fbe459b` |
| `dose1.npz` | `1897b2c5071a6eb9e510d5e206188bbd19faf3cfdd651b70d404c1d0b84bf6c3` |

此前已在这三日的两剂量和部分延后给药时点比较预测中态、同孔错换、当前观测重启、整段直达及蛋白读出，后续报告还研究了隐状态流和观测更新。已有测试曝光涉及同一批采集日。上述指纹为迁机前的既有回执；若原始压缩包可用，按上轮入口执行 `python -B prepare.py --archive source/SourceData.zip --out panel` 可复建这两个 EKAR 剂量面板。新机实际生成的位置、指纹和数值验收以执行回执为准。[面板与预测复核](../2026-12-10-ekar-branch/verification.json) · [此前隐状态流实验](../../shared-hidden-state/2026-12-10-predictive-latent-flow/REPORT.md)

## 其他真实 RNA 分支提供的边界

- **A375 换药／撤药。** 远程登记 `/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-01-predictive-state/sequence-audit/source/GSE306207_A375_Seq_All_Samples_TPM.xlsx`。2 µM I-BET726 72 h 后，分为无药 72 h 或 10 µM 奥沙利铂 72 h。工作簿有 62,710 个唯一基因，列名 `S{1,2}_A375_{NC,IBET726,IBET726W,726_Oxa}`，对应 GSM9194773–GSM9194780。1 个训练编号仅能提供 1 份后缀差模板。2,048 轴上历史零差和另一编号模板 RMSE 分别为 0.373976、0.206981。真实反向顺序和第二药单用均缺失，数据库只支持验证这个共同首段下的群体表达差。[GEO 系列](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306207) · [列名、样本号与 TPM 打包](../../state-prediction/2026-12-01-server-rollout/dynamics/prepare_gse306207.py) · [历史重复编号对照](../2026-12-05-belief-interventions/action-rna/REPORT.md)
- **WM989 的序贯处理克隆。** `/root/autodl-tmp/lcw_v5_report10_20261203/history/{wm989_groups.tsv,wm989_counts.npz,wm989_routes.json}` 可连 `library,clone,n`。三个首段各 28 天，三个次段中一条提前至 17.5 天，匹配 28 天终点时排除。相同克隆在切点与两支终点各至少有两个细胞的 7 种比较分别有 16、9、18、6、4、12、4 个合格克隆。该研究可核对切点实测 RNA 的同首段克隆错换；原生整理后的克隆集按终点能否检出预筛，覆盖有此条件，且缺逐克隆未经处理的起点 RNA。多条克隆共享同一亲本和分支文库。[作者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11003565/) · [筛选与计数代码](../../historical-versions/v5/2026-12-03-report10/history/wm989_extract.R) · [历史逐分支支持](../../historical-versions/v5/2026-12-03-report10/history/server/wm989.json)
- **IRIS 的顺序发育信号。** 同一历史目录的 `iris_condition_counts.npz` 有 `counts,genes,n`，同目录 `GSE289836_barcode_mappings_true_annotated.csv.gz` 以 `barcode_number` 标识条件。`step2_` 与 `step3_` 各编码六条信号通路，hM_d4 的两段分别为 24 h 与 48 h。阈值为每条件至少十个单条码细胞时，12 种有终点首段形成 23 条路径，其中 6 种首段产生 20 个合格两臂差。正式词表实测 2,046 轴。条件均值属于同一批，无按培养编号匹配的无处理起点，两个互换留出折不会产生新的独立培养。[论文时间表](https://doi.org/10.1038/s41592-026-03213-8) · [作者系列](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE289836) · [条件计数回执](../../historical-versions/v5/2026-12-03-report10/history/iris_sources.json) · [既有读取与分支基线](../2026-12-05-belief-interventions/action-rna/experiment.py)
