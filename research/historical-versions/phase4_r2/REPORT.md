# LatentCellWorld v5 Phase IV-R2

2026 年 11 月 30 日，北京时间。远程 Linux 回归 81 项全部通过。Cuomo 和 Jerber 的四种留出方案上，自主冻结表示均落后于 RNA + KRR。外部 SE‑600M 在 Jerber 供体留出中领先 8.5%，该划分共享培养背景，其他 Jerber 划分的差距均低于 0.3%。Parse 的结构化 Predictor + Flow 改善同中心生成臂的分布评分，直接 RNA 基线的分布和均值误差更低。H1 和 H2 的既定通过条件未满足，H3 有局部形状证据，空间邻域的贡献限于静态掩码任务。按协议暂停模型扩容。

[失败与不及预期结果复盘](#失败与不及预期结果复盘) · [研究改动与核心代码实现](#研究改动与核心代码实现) · [关键图表](#关键图表) · [12 项交付索引](#12-项交付索引)

## 环境和追溯

远程使用 Linux、Python 3.10.8、PyTorch 2.5.1+cu121、NumPy 1.26.4、h5py 3.12.1 和 RTX 4090。挂载盘约有 249 GiB 空间。主机指纹与已有固定值匹配。已有本地凭据认证失败，改用用户授权凭据的隐藏输入后恢复。远端训练使用 FP32 并关闭 TF32。Linux 回归 81 项通过，耗时 6.33 秒。本地 Windows 为 80 项通过、1 项失败，失败发生在测试试图覆盖仍有活跃内存映射的 `coords.npy` 时。远端前后 42 项校验均通过，本地核心清单 42 项和历史 R2.1 回传 18 项逐字节匹配。[测试日志](results/continuation/pytest.log) · [本地核验](manifests/local_integrity.json) · [远端校验](results/continuation/core_after.log)

## 数据及进度

| 阶段 | 实际交付 | 证据缺口 |
|---|---|---|
| R2.0 | 数据审计、核心源码哈希、历史合成基准对照 | 非脑切片缺可信物理切片边界 |
| R2.1 | 10 项合成模型、5 个 Oracle、条件与源消融及残差对照 | 已补重训消融和单批梯度诊断。训练全程的梯度冲突仍待量化 |
| R2.2 | Smoke、15 次神经训练、固定掩码和冻结检查点诊断 | 两位留出供体限制组织与 assay 的独立分层。Teacher 训练轨迹和逐维消融未复建 |
| R2.3 | Cuomo 与 Jerber 各三种子，分留出轴、阶段和 SE‑600M 外部对照 | 预训练重叠未取得研究级判定。独立培养重复与额外群体统计对照未完成 |
| R2.4 | 12 位供体四折、RNA 和冻结表征基线、结构化 Predictor 和完整生成回放 | 细胞组成恢复缺少针对生成样本的已验证分类器。干预泛化超出单条件数据的监督范围 |
| R2.5 | 三张脑切片静态掩码、邻居均值、结构化邻域和随机对照 | 真实细胞类型组成无法匹配，程序需要满足脑面板覆盖要求 |
| R2.6 | 保留谱系准入记录，BMMC 完成同细胞配对和站点与供体隔离审计 | 可选模型实验未启动 |

[数据与划分细节](DATA_AUDIT.md) · [实际执行方案](EXPERIMENT_PLAN.md) · [阶段决策](DECISIONS.md)

## R2.1 合成误差归因

同样用 Ridge 直接读取表达均值，RNA、PCA、冻结 v5 latent 的 RMSE 分别为 0.26419、0.26632、0.27085。把 latent Ridge 的监督目标改为潜空间中心并经冻结 Decoder 读出后，RMSE 为 0.32985。原 Predictor 的确定性读出为 0.55288。两者的 checkpoint 选择目标有差异，结构和优化贡献待拆分。真实终点潜中心加真实残差为 0.15691，预测中心加真实残差为 0.47888。原 O5 回执的中心名称有误，实际使用真实中心加 Flow 残差，RMSE 为 0.16866。Astra MAX 复算了原始逐行结果。

Flow 在固定预测中心的 Energy 为 0.26214，经验残差 0.27591，高斯残差 0.27849。生成代码中的观测协方差固定，当前衡量范围为这一合成分布；真实形状泛化待评。条件输入对神经 Predictor 有影响，关闭条件在三组中两组改善 RMSE。Ridge 只用条件和背景的误差低于加入源群体的拟合。两个留出条件限制了结论的外推范围。[误差归因明细](ERROR_ATTRIBUTION.md) · [逐行结果](results/r21_full/rows.csv)

## R2.2 Tabula Pilot-A

使用同一个 10,000 细胞、2,000 基因档案，9 位供体按 5/2/2 划分。AE、无固定坐标 JEPA 和随机固定坐标 JEPA 均用 2,000 步、batch 64、AdamW 0.0003 及三个种子。结果以验证集 RMSE 选择权重，九组最优检查点均在第 2,000 步。AE 单次约 6～7 秒，JEPA 单次约 90 秒；逐次数据读取耗时、显存峰值及参数量见回执。AE 有梯度参数 261,224 个，两组 JEPA 约 406,000 个，结构和损失不同。PCA 沿用同输入的 Smoke 对照。

| 表征 | 留出测试重建 RMSE | 24 维有效秩范围 |
|---|---:|---:|
| PCA | 0.50836 | 未记录 |
| AE | 0.52376 ± 0.00164 | 2.82–3.85 |
| JEPA 无固定坐标 | 0.54133 ± 0.00027 | 2.10–2.23 |
| JEPA 随机固定坐标 | 0.54091 ± 0.00106 | 2.03–2.48 |

冻结诊断覆盖两位供体、2,376 个留出细胞和 694,000 个隐藏表达值。六臂三种子共 18 次表示回放，改变隐藏原始值后，潜向量和重建输出的最大变化均为零。跨种子 CKA、逐基因及逐细胞 Pearson、均值和方差恢复见回执。Reactome 与匹配随机臂的掩码 RMSE 分别为 0.54375 和 0.54670，PCA 与 AE 分别为 0.57713 和 0.58419。AE 训练使用完整输入，AE/PCA 在推断时以训练均值填补，JEPA 使用原生掩码接口。完整输入下，Reactome 的有效秩约 2.06/24，PCA 约 4.00/24，表明表示方差集中于少数方向。[冻结诊断](results/continuation/tabula_diagnostics/) · [训练曲线](figures/tabula_validation.png)

## R2.3 冻结表示预测

观察来源是按阶段分别取样的同背景群体。Cuomo 按供体留出，在 1,664 个实测 RNA 特征空间评价。Jerber 分别按供体、培养池和连通分量留出，在 1,880 个实测基因上评价。每个供体内先平均其可用阶段和群体，随后等权平均供体。以下为三次评估种子的均值；确定性臂的重复数值用于配对，三个种子复用同一批供体。

| 数据和评估方式 | Persistence | RNA + KRR | PCA + KRR | AE + KRR | JEPA + KRR | 随机固定坐标 + KRR |
|---|---:|---:|---:|---:|---:|---:|
| Cuomo 供体，115 位 | 0.64739 | **0.31008** | 0.34357 | 0.35331 | 0.36270 | 0.36643 |
| Jerber 供体，178 位 | 0.33328 | **0.08346** | 0.09400 | 0.09793 | 0.10107 | 0.09904 |
| Jerber 培养池，178 位 | 0.33328 | **0.13755** | 0.14176 | 0.14432 | 0.14808 | 0.14932 |
| Jerber 连通分量，178 位 | 0.33328 | **0.14624** | 0.14913 | 0.14899 | 0.14882 | 0.14856 |

严格分量留出中，7 位供体的小分量及 171 位供体的主要分量，RNA + KRR 分别为 0.09690 和 0.14826。等权平均分量约 0.12258，两个分量的 RNA + KRR 也都低于表内的冻编码器版本。第三个分量缺少阶段对。三个种子和逐供体对照不可解释为三个独立培养重复。所有臂在测试使用相同目标和参照，同一参照下 Δ-RMSE 与目标 RMSE 相同。

同阶段、同实验背景的源群体置换在可配对子集平均增加 RNA Ridge 的误差，表明真实源状态在这些比较里有可读出的信息。冻编码器用不同平台的 Tabula 训练，Cuomo 使用发布表达尺度，Jerber 使用 CP10k 的自然对数。表示容量、预训练目标、跨平台尺度和缺失基因处理共同影响结果。当前比较支持这套自主隐空间没有达到既定 5% 实用效应门槛，尚未独立估计各因素的贡献。[指标与配对差](BASELINE_COMPARISON.csv) · [逐种子、逐群体原始结果](results/continuation/) · [源置换](ABLATION_RESULTS.csv) · [误差图](figures/probe_relative_rmse.png)

## R2.4–R2.6

Parse 100K 审计验证 PBS 参考群体与发布终点各 50,000 个细胞。四折按供体冻结，每折留出三位供体。远端 CPU 对 100,000 个细胞逐块核验计数，用完整文库总量计算 CP10k 后取 log1p，在 1,996 个实测基因上比较五项 RNA 基线。逐供体等权 RMSE 为平均位移 0.07423、RNA Ridge 0.08281、RNA KRR 0.08394、Persistence 0.10626、训练终点均值 0.11670。Ridge 与 KRR 用外层训练折内的留一供体误差选择超参数。同一实测面板的冻结 Reactome 潜空间经 Ridge 和 KRR 直接预测表达均值，三种子平均 RMSE 分别为 0.09097 和 0.09644。固定中心 Flow 和结构化 Predictor 结果见后文。 [RNA 回执](results/continuation/parse_rna_receipt.json) · [潜空间回执](results/continuation/parse_frozen_receipt.json) · [样本与划分](manifests/parse_100k_audit.json)

三张 Xenium 脑切片分别留出，针对相同掩码基因比较 RNA 和邻域。在留出切片推断时，一半同切片细胞的表达可见，邻域固定为八个最近可见细胞。真实邻域特征加 RNA Ridge 在阿尔茨海默病、胶质母细胞瘤、健康切片分别从 0.81823、0.84380、0.86045 降到 0.80583、0.82847、0.85163。把邻域分配在切片内打乱后，RMSE 为 0.81751、0.84294、0.86085。三切片设计将供体与组织病理状态绑定，结论限于当前静态可观测邻域设定。[空间原始结果](results/continuation/spatial.json)

保留简单邻居统计作为结构化读出的强基线。BMMC 已通过同细胞模态配对准入。cHSPCTrack 仍缺可信克隆身份，谱系扩展停在准入阶段。[复现入口](README.md) · [产物校验](SHA256SUMS)

## R2.1 优化归因补充

在相同数据、冻结表征、损失与 480 步训练预算下，原转移头得到 0.46820 RMSE，参照差分 MLP 为 0.53989，原转移头优化参数量更大。两者在固定源后分别改善到 0.41010 和 0.41687。原转移头完整条件输入优于固定条件的重训对照（0.55142）。历史 checkpoint 的单批梯度探测确认转移头、程序分支和 ActionEncoder 可获得梯度，Decoder 冻结。详见 [误差归因补充](ERROR_ATTRIBUTION.md#r21-补充优化诊断)。

## 生物程序补充对照

Reactome 98 的八个程序由人类非 IEA 注释与固定 Tabula 面板交集确定。随机对照对程序矩阵的基因行作同一次置换，保持程序大小、面板覆盖与程序间交叠。两臂使用同样的三种子、训练步数、架构与静态检查点选择。Tabula 留出 RMSE 为 0.53907 ± 0.00129（Reactome）和 0.54174 ± 0.00059（随机）。这约为 0.5% 的静态改善，5% 阈值适用于后续状态预测。

| 冻结 KRR Probe | RNA | Reactome 程序 | 匹配随机程序 |
|---|---:|---:|---:|
| Cuomo 供体留出 | 0.31008 | 0.36678 | 0.37424 |
| Jerber 供体留出 | 0.08346 | 0.10020 | 0.10055 |
| Jerber 培养池留出 | 0.13755 | 0.14516 | 0.14612 |
| Jerber 严格连通分量留出 | 0.14624 | 0.14831 | 0.14889 |

真实程序相对匹配随机程序的汇总改善约 0.35%–1.99%。四组结果仍由 RNA + KRR 领先。成员清单、面板边界和逐群体分数可用于复核，证据限于这组程序、模型容量和冻结数据划分。[程序清单](results/reactome_panel/program_manifest.json) · [逐群体回传包](results/reactome_probe_evidence.tgz) · [指标表](BASELINE_COMPARISON.csv)

SE‑600M 从官方发布仓库固定提交下载到本机，两份大文件与官方 LFS SHA‑256 匹配。远端直连 Hugging Face 超时后使用既有 SFTP 桥上传，远端三项 SHA‑256 均通过。32 个 Tabula 细胞的推断产出有限且行顺序一致的嵌入。Cuomo、Jerber 和 Parse 的外部参考已完成。公开语料索引支持 Tahoe 参与预训练，留出研究的重叠证据见数据审计。[本地权重校验](resources/se600m/SHA256SUMS) · [数据审计](DATA_AUDIT.md)

## 结构化空间读出补充

复用核心 `SpatialRelation`，以同一中心可见面板、邻居预算、三张留出切片、掩码和 500 步训练比较三臂。实测邻域与随机组使用同一网络，RNA-only 关闭邻居输入。训练批次 128，CUDA FP32，固定种子 7、17、29。每臂每切片按全部掩码细胞汇总，表中为三种子均值。

| 留出切片 | RNA-only | 结构化真实邻域 | 同切片打乱邻域 | RNA + 邻域均值 Ridge |
|---|---:|---:|---:|---:|
| 阿尔茨海默病 | 0.81150 | 0.80202 | 0.81207 | 0.80583 |
| 胶质母细胞瘤 | 0.85236 | 0.84243 | 0.84945 | 0.82847 |
| 健康 | 0.86526 | 0.86108 | 0.86954 | 0.85163 |

追加重放精确复现 27 个历史 RMSE，并比较 18 个度数与组成代理对照。重连保持发送和接收节点各自的度数。组成代理组还保持每个目标的八邻居表达聚类直方图。八类聚类由训练切片参考细胞的可见表达基因拟合，留出切片使用冻结聚类器。脑文件缺细胞类型字段，`niche` 和 `region` 无有效值。真实细胞组成与物理距离仍未匹配。[45 组远端回执](results/continuation/spatial_matched/receipt.json) · [图与训练日志](results/spatial_matched_evidence.tgz)

| 留出切片 | 真实结构化邻域 | 保持度数重连 | 保持度数及组成代理 | 简单距离加权聚合 + Ridge |
|---|---:|---:|---:|---:|
| 阿尔茨海默病 | 0.80202 | 0.81313 | 0.81305 | 0.80549 |
| 胶质母细胞瘤 | 0.84243 | 0.84843 | 0.85329 | 0.82768 |
| 健康 | 0.86108 | 0.87021 | 0.86805 | 0.85125 |

真实邻域在三个切片的三种子均值均优于重连组。简单距离加权的一跳聚合在两张切片领先结构化读出。八个固定 Reactome 程序与 264 基因脑面板的最大交集为 9，低于预先固定的 30 基因准入要求。空间程序锚定和掩码程序评分停在面板准入阶段。[简单图基线回执](results/continuation/spatial_graph_baseline.json)

Cuomo 的冻结 SE‑600M 输出已按 36,044 个输入细胞逐行校验。兼容推断使用 CUDA BF16，仅取发布模型的 2,048 维细胞分量，去掉 10 维数据集分量。115 位留出供体的等权 RMSE 为 SE‑600M + KRR 0.30621、SE‑600M + Ridge 0.31094、同批 RNA + KRR 0.31008。相对 RNA + KRR 改善约 1.25%。SE‑600M 是单个冻结检查点，原始训练语料重叠未知。Cuomo 输入经 log2 到自然对数换算并保留固定实测面板。 [远程逐供体结果](results/continuation/r23_se_cuomo_7/rows.csv) · [推断日志与回传包](results/se_cuomo_evidence.tgz)

Jerber 的 161,584 个细胞以同一冻结权重编码，评分复用冻结划分和 1,880 个实测基因。SE‑600M 只有一个外部权重。以下按同一供体内的可用群体及阶段对汇总，再在每行对供体等权。严格留出第三分量缺阶段对，两个可评估分量分别列出。[逐群体评分](results/continuation/r23_se_jerber_7/rows.csv)

| Jerber 留出 | 供体数 | RNA + KRR | SE‑600M + KRR | SE‑600M + Ridge |
|---|---:|---:|---:|---:|
| 供体 | 178 | 0.083457 | 0.076357 | 0.078490 |
| 培养池 | 178 | 0.137550 | 0.137145 | 0.149781 |
| 严格连通分量，供体加权汇总 | 178 | 0.146243 | 0.145875 | 0.146085 |
| 严格连通分量，小分量 | 7 | 0.096898 | 0.096807 | 0.101921 |
| 严格连通分量，主要分量 | 171 | 0.148263 | 0.147884 | 0.147893 |

## Parse 100K 固定中心生成诊断

沿用供体四折和冻结 Reactome 表征与解码器。每个参考和终点群体固定抽 512 个细胞。所有生成臂使用同一潜空间中心，由源群体中心加训练供体平均位移得到。Flow 与它的源群体均值投影以 300 步训练，残差池与高斯协方差只使用训练供体。全部生成臂对同一批 128 个终点评价细胞生成 128 个预测细胞，采用三个配对评估种子。Energy 是除以维数平方根的经验 V-statistic。表达均值 RMSE 用固定的 512 个观测细胞均值。均值显示在共同 log1p(CP10k) 的 1,996 基因面板上。训练及评估复用同一固定候选配置。

| 残差生成臂 | Energy | 表达均值 RMSE | 方差 RMSE |
|---|---:|---:|---:|
| 确定性中心 | 0.67933 | 0.43365 | 0.65176 |
| 高斯残差 | 0.46054 | 0.42974 | 0.61578 |
| 经验残差 | 0.45971 | 0.42893 | 0.61430 |
| Flow | 0.42877 | 0.42805 | 0.60387 |

Flow 相对经验残差的供体等权 Energy 下降 6.73%，12 位供体的配对差方向一致。表达均值 RMSE 下降 0.00089，远高于直接预测 RNA 均值的平均位移基线。基线使用全部细胞估计均值，两类结果的目标采样预算不同。固定中心比较支持该独立形状诊断中的生成收益。该实验只比较单一发布条件，对应的原结构化转移头对照见下文。[三种子四折回传包](results/parse_distribution_evidence.tgz) · [逐供体和抽样重复](results/continuation/parse_distribution/) · [复现入口](scripts/parse_distribution.py)

### Parse 结构化终点位置

冻结同一 Reactome 编码器及 Decoder，使用已发布单一条件的可学习表示和原结构化转移头。三个种子各跑四折，每折训练 300 步。逐供体均值 RMSE 为结构化转移 0.42755、潜空间平均位移经 Decoder 0.43365、同抽样的 RNA 平均位移 0.08927。真实目标中心经 Decoder 为 0.43287，逐细胞解码再平均为 0.42796。后两项用真实目标做诊断，揭示冻结编码和解码在该数据域已留下与转移误差相当的表达尺度差。固定中心 Flow 的 Energy 改善因此无法推及表达均值预测。[逐供体与 checkpoint 清单](results/continuation/parse_predictor/) · [远端回传包](results/parse_predictor_evidence.tgz)

Parse 外部冻结对照只编码已有抽样档案中的 6,144 个 PBS 参考细胞。按同一供体四折、同一 512 个参考及 512 个终点细胞、同一 1,996 基因比较。SE‑600M + KRR 为 0.09032，RNA + KRR 为 0.09119，RNA + Ridge 为 0.08822，SE‑600M + Ridge 为 0.08747。全细胞 RNA 平均位移仍单列为 0.07423，供体级差值受抽样预算影响。[逐供体与调参记录](results/continuation/parse_se600m_receipt.json)

### Parse 完整生成链路

回放核对每折冻结检查点与原始 Predictor RMSE，把结构化 Predictor 的预测中心同时用于确定性中心、高斯残差、经验残差和 Flow。三种子、四折、三次配对抽样合计 648 条评分。每次评估 128 个细胞，表达均值参照是固定的 512 细胞均值。MMD² 使用训练终点中位距离带宽，Sliced W1 用固定 64 个投影。训练平均源条件臂仅在推断时替换 Flow 的源记忆。[估计器及命令](results/continuation/parse_generator_replay/protocol.json) · [逐供体回执](results/continuation/parse_generator_replay/)

| 生成臂 | Energy | 中心化 Energy | MMD² | Sliced W1 | 均值 RMSE | 方差 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Predictor 中心 | 0.67319 | 0.43460 | 0.16923 | 0.65562 | 0.42755 | 0.65176 |
| 高斯残差 | 0.45777 | 0.22932 | 0.15850 | 0.51867 | 0.42400 | 0.61655 |
| 经验残差 | 0.45712 | 0.22957 | 0.15770 | 0.51939 | 0.42347 | 0.61498 |
| Flow | 0.42606 | 0.20146 | 0.15467 | 0.49679 | 0.42253 | 0.60470 |
| Flow，训练供体的平均源条件 | 0.42583 | 0.20124 | 0.15463 | 0.49654 | 0.42254 | 0.60458 |
| RNA 平均位移 + 经验残差 | 0.02011 | 0.00915 | 0.00789 | 0.12524 | 0.08927 | 0.14949 |

Flow 相比潜空间经验残差降低 Energy 6.80%，中心化后降低 12.25%。替换源记忆后的分数接近，供体特异的条件信息贡献缺乏证据。RNA 经验残差臂在六项评分均领先，生成矩阵约 31.0% 的元素为负，潜空间 Flow 约 8.5% 为负。两者均保留未截断的重现口径。直接 RNA 臂可用作评分参照，表达支持约束仍需单独验证。

## 阶段闭环与证据限制

H1 在现有训练和留出设置下未达到 5% 实用效应门槛。H2 在合成潜空间内有相对 MLP 的优势，真实数据上缺少同一潜空间、同一 Decoder 下完整 Ridge/KRR/MLP/Predictor 矩阵。H3 在两个固定中心口径都有形状收益，真实 RNA 强基线在整条生成链路上领先。H4 的 Reactome 相对匹配随机程序只有小幅差距，空间关联对静态重建具有预测价值，程序锚定与空间机制的联合收益缺数据。R2.3 的额外群体统计及完整置换矩阵、R2.2 的逐维消融和组织或 assay 分层、空间邻域潜表示恢复均未纳入本次已验证结果。按协议执行停止条件，Pilot‑B、Base/Large 与可选多模态训练暂缓。[阶段决策](DECISIONS.md)

SE‑600M 权重转移采用已有 SFTP 桥。Parse 外部对照第一次因脚本路径中多余的空格退出，修正后完成。空间对照第一次缺少 scikit-learn，在独立目录安装固定版本后完成。复跑结束重新核验远端 42 个核心文件。新增的实验代码在 `research/phase4_r2/scripts`。[远端失败与成功日志](results/continuation/) · [最终核心哈希核验](results/continuation/core_final.log)

## 失败与不及预期结果复盘

### 运行中断、异常与数据准入

| 事件 | 排查与处置 | 复核结果与当前状态 |
|---|---|---|
| Windows 回归 80 通过、1 失败 | `test_mmap_and_mixed_spatial_archive` 在 `Archive` 仍持有只读映射时覆盖 `coords.npy`。本次用临时文件与 NumPy 2.4.4 独立复现 `OSError`，错误号 22。释放映射后，重写并读回数组成功 | 文件生命周期冲突已定位。Windows 回归仍记为 80/1，远端 Linux 原回归 81/81。[原回归回执](../module_information_flow/evidence/windows_regression.json) · [最小复现回执](results/failure_recheck.json) · [远端测试日志](results/continuation/pytest.log) |
| R2.1 首次合成脚本退出 | Python 3.10 环境缺少 `hashlib.file_digest`。研究脚本改为分块计算 SHA‑256，再复跑合成对照 | 兼容修复后获得三种子原始评分。[首跑错误](logs/r21.log) · [复跑日志](logs/r21_full.log) · [逐行结果](results/r21_full/rows.csv) |
| R2.1 O5 回执标注错误 | 回查实际输入，O5 使用真实终点潜空间中心和 Flow 残差。按真实中心与预测中心的配对重算 | O5 RMSE 为 0.16866。使用相同 Flow 残差时替换为真实中心，RMSE 下降 0.32226。[误差归因](ERROR_ATTRIBUTION.md) · [逐行结果](results/r21_full/rows.csv) |
| SE‑600M 远端下载及依赖解析超时 | 下载改走已认证 SFTP 桥，模型和配置在远端复核 SHA‑256。依赖改用隔离目录与固定兼容版本 | 下载超时的网络根因未进一步定位。32 细胞验证和后续冻结评估完成。[实际执行方案](EXPERIMENT_PLAN.md) · [远端权重哈希](manifests/se600m_remote.sha256) · [推断日志](results/continuation/se_smoke_symbols.log) |
| Parse 外部对照首次退出 | 启动路径的文件名前多了一个空格，Python 报文件不存在。修正启动命令后重跑 | 6,144 个已抽样参考细胞完成编码，四折外部评分已回传。[首跑错误](results/continuation/se_parse_first_attempt.log) · [供体评分](results/continuation/parse_se600m_receipt.json) |
| 空间重连对照首次退出 | 隔离环境缺少 scikit-learn。在独立目录安装 scikit-learn 1.5.2 和对应依赖后重跑 | 45 组评分完成，其中 27 组原对照的 RMSE 精确复现。[首跑错误](results/continuation/spatial_matched_first_attempt.log) · [安装日志](results/continuation/spatial_dependencies.log) · [评分回执](results/continuation/spatial_matched/receipt.json) |
| BMMC 初次特征唯一性检查失败 | 36 个裸特征名跨模态重名。使用 `(模态, 特征名)` 复核唯一性，并核查每行 RNA 和 ADT 计数 | 90,261 行通过配对准入，融合模型未训练。[首跑错误](logs/bmmc_admission_initial.log) · [审计回执](manifests/bmmc_admission.json) |
| 空间程序与谱系任务未进入训练 | 脑面板与八个固定程序的最大交集是 9 个基因，要求至少 30 个。cHSPCTrack 缺少可信克隆身份 | 空间程序实验和克隆级预测均停在准入阶段。[空间覆盖回执](results/continuation/spatial_matched/receipt.json) · [数据审计](DATA_AUDIT.md) |

### 科学结果低于预期的原因与证据

| 低于预期的现象 | 已做排查及结果 | 当前归因边界 |
|---|---|---|
| 合成结构化预测落后于简单 RNA Ridge | 同一冻结潜空间的直接 RNA 读出为 0.27085，改为预测潜中心再经 Decoder 读出后为 0.32985。真实中心配真实残差的 RMSE 为 0.15691，预测中心配真实残差为 0.47888。匹配预算重训的原转移头为 0.46820，MLP 为 0.53989，历史 RNA Ridge 为 0.26419 | Oracle 将较大误差定位到中心预测路径。目标、Decoder、聚合和优化选择仍有交互，单批梯度诊断不足以确定训练全过程的梯度冲突。[误差归因](ERROR_ATTRIBUTION.md) · [重训回执](results/optimization_full/) |
| Tabula 静态表征方差集中，Reactome 增益较小 | 18 次固定掩码回放改变隐藏原始值后，潜向量和重建输出最大变化为零。Reactome 有效秩约 2.06/24，PCA 约 4.00/24。Reactome 与匹配随机臂的掩码 RMSE 为 0.54375 和 0.54670 | 本次扰动检查未发现隐藏值输入泄漏。有效秩、掩码接口和训练目标差异均需保留，检查点结果无法单独识别 Teacher 更新或少数潜变量的影响。[冻结诊断](results/continuation/tabula_diagnostics/) |
| 自主冻结表示未达到真实观察预测门槛 | 新增逐供体配对复算。Reactome KRR 的 RMSE 高于 RNA KRR 的供体数为 Cuomo 111/115、Jerber 供体留出 148/178、培养池留出 150/178、严格分量留出 127/178。严格分量另有 3 位供体打平 | 差距分布于大多数供体。供体数用于描述差异方向，严格分量仍只有两个独立可评分验证单位。表达尺度、预训练目标和压缩容量的贡献尚未分离。[配对复算](results/failure_recheck.json) · [统一指标](BASELINE_COMPARISON.csv) |
| Parse 结构化预测的表达均值误差明显偏高 | 同抽样预算下，Predictor RMSE 0.42755，RNA 平均位移 0.08927。即使使用真实目标逐细胞编码后解码，RMSE 仍为 0.42796 | 真实目标检查将主要差距定位到冻结编码与解码链路。现有结果不能拆分 Encoder 和 Decoder 各自的贡献。[真实目标对照](results/continuation/parse_predictor/) |
| Flow 的形状收益未转化为强基线优势 | 固定结构化 Predictor 中心，Flow 在 12/12 位供体降低潜空间经验残差的 Energy，平均减少 0.03106。以训练平均源替换真实源后，两臂在供体中互有胜负，原 Flow 的平均 Energy 高 0.000225。直接 RNA 经验残差在 12/12 位供体取得更低 Energy | 局部形状收益成立，供体特异源信息的贡献仍未确认。该 RNA 基线含约 31.0% 负值，Flow 含约 8.5% 负值。分布评分与表达支持约束均应保留在解释中。[估计器和原始数据](results/continuation/parse_generator_replay/) · [配对复算](results/failure_recheck.json) |
| 结构化空间读出未稳定超过简单聚合 | 真实邻域在三个切片的种子均值上均优于保度重连与组成代理重连。简单距离加权聚合在三张切片中的两张领先结构化读出 | 邻域含静态预测信息。现有三切片中供体、切片和病理状态绑定，表达聚类代理也缺少真实细胞类型标注验证。[空间评分](results/continuation/spatial_matched/rows.csv) · [简单图基线](results/continuation/spatial_graph_baseline.json) |

## 研究改动与核心代码实现

本轮实际提交物是 `research/phase4_r2/scripts/` 下的实验实现、配置和回执。研究脚本导入 `src/world` 的现有模块，用新对照检验每一段链路。报告中的“待确认后同步”指后续可单独评审的实验功能。本轮本地 `src` 的文件内容与实验前的 42 项源码清单一致。[源码哈希](manifests/core_before.sha256) · [远端最终核验](results/continuation/core_final.log)

| 研究改动 | 实际新增的能力与入口 | 复用的框架代码 |
|---|---|---|
| 合成误差归因与匹配重训 | 将表达读出、潜空间中心、残差形状分别设为可替换对照。用三个种子重训原转移头与 MLP，并记录分支梯度和参数更新。[归因脚本](scripts/synthetic_attribution.py) · [重训脚本](scripts/synthetic_optimization.py) | `LatentWorld` 的编码、解码与转移模块 |
| Reactome 锚定及匹配空模型 | 将固定基因顺序映射到八个有版本记录的程序。随机对照对整个成员矩阵统一置换基因行，保持各程序大小、总覆盖和重叠。[程序构建](scripts/reactome_programs.py) · [训练入口](scripts/tabula_budget.py) | `GeneEncoder` 的 `program_matrix` 接口及原有表征损失 |
| 冻结表征与泄漏诊断 | 统一隐藏位置和评价支持，导出逐基因、逐细胞重建统计、有效秩、跨种子 CKA 和隐藏值扰动差。以冻结的 SE‑600M、RNA 和 PCA 对照观察预测。[冻结诊断](scripts/tabula_diagnostics.py) · [观察预测](scripts/observation_probe.py) · [外部嵌入](scripts/se600m_embed.py) | `GeneEncoder` 与 `RepresentationDecoder` |
| Parse 完整链路回放 | 核验记录中的 checkpoint 哈希，复算 Predictor 的原始 RMSE，再用同一中心比较确定性、高斯、经验残差和 Flow。加入平均源记忆和直接 RNA 参照，按供体汇总。[回放入口](scripts/parse_generator_replay.py) · [复核回执](results/failure_recheck.json) | `ProgramAnchoredTransition`、`LatentFlow` 与 `RepresentationDecoder` |
| 空间重连与简单图基线 | 保持发送及接收节点的度数。组成代理重连额外保持每个中心的八邻居聚类直方图。另用距离加权的一跳聚合作可读的 Ridge 基线。[重连实现](scripts/spatial_matched.py) · [简单图基线](scripts/spatial_graph_baseline.py) | `SpatialRelation` 与实验读出头 |

### 框架现有调用链

`GeneEncoder` 使用表达值及观测掩码生成细胞潜向量。`PopulationEncoder` 聚合有效细胞形成群体记忆。`ProgramAnchoredTransition` 输出群体终点中心。`LatentFlow` 提供以记忆为条件的残差样本。`LatentWorld.decode` 把潜向量恢复至标定前尺度，再调用 `RepresentationDecoder`。实验训练可通过 `freeze_representation()` 冻结 Encoder、Teacher、Decoder 和掩码预测头，使转移头或生成路径的比较在固定表征上进行。[模型入口](../../src/world/model.py) · [编码器](../../src/world/encoder.py) · [转移头](../../src/world/transition.py) · [解码器及 Flow](../../src/world/generative.py)

现有模型 `LatentWorld.forward` 的核心计算摘录如下。`center_samples` 打开后，采样残差按群体去中心，并在多细胞时按样本数校正尺度。

```python
info, memory = self._condition(
    source, action, null_action, source_kind, spatial_mode
)
residual = self.flow.sample(memory, n, steps, noise)
if self.config.center_samples:
    residual = residual - residual.mean(1, keepdim=True)
    if n > 1:
        residual = residual * math.sqrt(n / (n - 1))
z = info['mean'][:, None] + residual
expression = self.decode(z)
```

### 研究脚本如何实现关键对照

**匹配程序矩阵。** 构建脚本按固定的 Ensembl 轴写入 `programs.npy`。训练脚本在随机臂对整个矩阵按同一个索引重排行，调用原有 `LatentWorld` 构造函数。两个训练臂因此共享一份基因轴和同形矩阵。[训练代码](scripts/tabula_budget.py)

```python
programs = torch.from_numpy(
    np.load(args.program_matrix, allow_pickle=False)
)
if args.arm == 'random_anchor':
    programs = programs[permutation]
model = LatentWorld(config, program_matrix=programs)
```

**同中心回放。** `replay_fold` 把已核验的结构化中心交给每一种潜空间残差对照。下列摘录展示共同的解码计算。独立 RNA 参照使用自己的平均位移中心。Flow 的源记忆消融沿用同一中心与配对噪声，便于辨别评分变化来自位置还是形状。该脚本调用 `world.decoder` 读出其回放坐标，现有模型入口 `LatentWorld.decode` 另包含尺度逆变换。[回放实现](scripts/parse_generator_replay.py) · [评分配置](results/continuation/parse_generator_replay/protocol.json)

```python
predictions = {
    name: world.decoder(anchor[:, None] + centered(delta))[:, :, observed]
    for name, delta in variants.items()
}
```

**空间对照。** `rewire` 在切片内交换两个中心的邻居，拒绝造成重复边的交换。组成代理臂只在两个被交换邻居的代理标签相同的时候交换。`audit_graph` 检查邻居数、发送度数、每个中心的类别计数差和边长分布，图归档可逐边复核。代理聚类使用训练切片参考细胞的可见基因，掩码中心的目标基因不进入聚类拟合。[重连及审计](scripts/spatial_matched.py) · [图回执](results/continuation/spatial_matched/receipt.json)

**工程验收边界。** 本轮确认了对照实现可复现、冻结检查点可回放和基线可复核。当前实验结果支持把这些脚本用于机制诊断与基准评估。跨域解码、供体特异 Flow 和结构化空间模型尚无足够证据改变核心模型的默认设置。[阶段决策](DECISIONS.md) · [复现入口](README.md)

## 关键图表

**Tabula Pilot-A 验证误差**。按优化步展示三种子均值。[原图](figures/tabula_validation.png)

![Tabula Pilot-A 验证误差曲线](figures/tabula_validation.png)

**观察预测相对误差**。纵轴为相对 RNA + KRR 的 RMSE 变化，零线表示持平。[原图](figures/probe_relative_rmse.png)

![四种留出方案相对 RNA + KRR 的误差](figures/probe_relative_rmse.png)

**潜空间方差分布**。每个点对应一次训练，24 维表示的协方差谱压缩为一个有效秩指标。[原图](figures/tabula_effective_rank.png)

![Tabula 潜空间有效秩](figures/tabula_effective_rank.png)

## 12 项交付索引

| # | 交付项 | 内容 |
|---:|---|---|
| 1 | [REPORT.md](REPORT.md) | 完整汇报，含关键实验、失败复盘、图表及证据边界 |
| 2 | [SUMMARY.md](SUMMARY.md) | 阶段结论、主要效应与停止判断 |
| 3 | [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) | 实际执行的预算、口径和补充验证 |
| 4 | [DECISIONS.md](DECISIONS.md) | 各阶段的继续条件、停止门槛与依据 |
| 5 | [DATA_AUDIT.md](DATA_AUDIT.md) | 数据身份、划分、基因面板和重叠检查 |
| 6 | [ERROR_ATTRIBUTION.md](ERROR_ATTRIBUTION.md) | Encoder、Predictor、Decoder 与 Flow 的定量归因 |
| 7 | [BASELINE_COMPARISON.csv](BASELINE_COMPARISON.csv) | 按阶段、口径、种子及评价单位记录模型评分 |
| 8 | [ABLATION_RESULTS.csv](ABLATION_RESULTS.csv) | Oracle、输入破坏、重连图和各类消融评分 |
| 9 | [results/](results/) | 逐种子、逐独立单位回执及首跑和复跑证据 |
| 10 | [figures/](figures/) | 训练曲线、基线比较和潜空间诊断图 |
| 11 | [README.md](README.md) | 复现入口、运行命令和本次失败复核命令 |
| 12 | [SHA256SUMS](SHA256SUMS) | 实验产物完整性清单 |
