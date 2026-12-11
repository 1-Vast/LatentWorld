# 世界模型核心与生成

本主题回答三层问题：只用起点群体 RNA、实验背景与真实时距，共享状态转移能否预测实测未来；在不配对 RNA/ATAC、单细胞克隆谱系与药物等观测下，模型学到了什么、哪些量不可辨识；生成端能否在保留单个后代边际的同时预测同一谱系多个后代的联合命运。证据覆盖 Cuomo/Jerber 发育时序、sci-Plex3/A549 药物与持续暴露、GSE100521 干预分支、果蝇非配对多模态、CellTag/Biddy/LARRY 谱系数据及 212.30 GB 正式预训练语料。边界：多数结果为群体均值、回顾性或内部交叉验证；正式预训练语料只通过读取验收，未训练、未报告收益；核心预测能力的一项验收未通过。

## 研究问题与实验设计

**首版核心合并与十轮架构（2026-12-02-core-integration）。** 研究以起点 RNA 定义群体状态、用同一转移连续推演，并把同细胞辅助标签与独立采集群体统计量分开接收。十轮架构对比在相同 64 个基因、两个初始种子、100 次更新下比较 16 维低秩线性、平坦 MLP、生产 GeneEncoder、开环多步目标、速度损失、起点残差与增量收缩；Cuomo 与 Jerber 分别使用 33/18/18 与 95/27/7 条历史，拟合/验证/测试覆盖 102/40/24 名互不重叠的 HipSci 供体。主指标为综合 RMSE：先按每个快照的 64 个基因求 RMSE，相邻实测起点的一步与仅首端实测输入的开环各占一半，按培养组（Cuomo）或供体（Jerber）等权后取两种子均值，越低越好。同一实验包另报告生产模型（PBMC 2,048 细胞预训练、Tabula TSP1/TSP10 验证、Jerber 117 条历史、7 个留出供体，单位为预训练基因尺度）、药物（sci-Plex3 487 个实测井，56/21/24 个药与 28/11/12 个物理载体组，原始归一化表达）、持续暴露（A549 训练 84/验证 5/测试 10 条路径）与独立非配对 ATAC 接收（GSE190149，270 项未来预测分数、24 组等价转移区间）。

**三十轮检验：误差归因、真实分支与潜时间/组成/ATAC（2026-12-02-three-tests）。** A 组沿用 16 维低秩已训练权重（Cuomo 33/18/18、Jerber 95/27/7 条历史），把终点误差逐元素分解为起点重建与位移两项并加交叉项，十轮分别检验源 RNA 加预测位移、残留残差、分阶段解码校准、预测隐位移读出、阶段特异转移与开发集融合，另报告三种同预算直接法与原生 Transformer。B 组使用 GSE100521 的 12 位供体：六人拟合、两人开发、四人最终留出，主对比为同供体 IL4 与 IL10 末段 24 小时表达差，另设 MP−AZM 副对比；从六位拟合供体的载体臂独立选 512 个探针，并另报全部 12 人逐人留出、每折重选探针。该组还包含 Waddington-OT 两培养序列（D6→D8 共同首段后预测 D9/D10/D12 两条件之差，共 6 个分数）与 GSE140802 姐妹克隆（44 个克隆同时测得两臂 D6，其中 15 个有双臂 D4）。C 组检验潜时间（WOT 隐藏起始日在三个重编程条件下的 Beta 进度）、细胞组成（Jerber 每供体/阶段 10 个归档细胞）与 ATAC（果蝇天然非配对 96 基因；GSE305370 人 CD34+ 四供体 D2/D3/D7，每样本 96 个 RNA 核与另 96 个 ATAC 核，18,181 个共有特征中折内选 128 个基因，四折留一供体）。指标为留出组真实未来 RNA RMSE（越低越好）或两条实测分支/配对群体响应差的 RMSE。

**非配对多模态能学到什么（2026-12-02-unpaired-training）。** 数据为果蝇胚胎 GSE190149 的天然非配对 RNA 与 ATAC：全研究覆盖 0–20 小时、11 个重叠采集窗，质控后 547,805 个 RNA 核与 976,460 个 ATAC 核，本轮只用彼此不重叠的 4 个窗。训练取前三窗 2761 个 RNA 核（每窗抽 93 个）与另三个窗各 64 个 ATAC 核，按训练侧 RNA 选 96 个高变基因，在 dm6 RefGene 转录起始位点两侧 2 kb 内得到 1,106 个峰–基因联系。设计为 15 个臂×3 种子×2 个留出文库×3 个跨度，共 270 个逐组分数；另做五次跨模态群体检索，以及以线性规划求「与已拟合转移在训练起点上输出完全相同」的替代转移可行区间。主指标为每个留出库按真实后续群体 96 维表达均值计算的 RMSE，先分库再对两库、三种子等权，越低越好；附加指标为检索命中数（最高 5/5）与最不确定分量的可行区间宽度（百分点）。

**v4 正式入口与分支验收（2026-12-02-v4-integration）。** 研究把第三阶段验收方法放入正式评估入口，并在四个阶段上检验：Stage 1A 学习群体状态、Stage 1B 学习自然转移、Stage 2A 单药改变转移、Stage 2B 按实际路径训练与续推。新增十轮外折筛选针对「预测中态能否解释群体间分支差」：GSE100521 的 12 位留出供体共 72 个末动作对（每折每对有 8 位训练供体、256 个共同探针），LARRY 44 个有双臂 D6 的克隆与 15 个有双臂 D4 的克隆；供体三折、克隆五折合计 160 次实际改变开发预测的比较。指标为同一首段后组内分支 RNA 差 RMSE（越低越好）、两阶段减参照的配对差及其描述性 95% 区间；在正式模型上另用 sci-Plex3 的 54 个留出井（9 个物理组）评估 191 对实测单段响应差的 RNA 误差。

**世界模型 30 轮（2026-12-02-world30）。** 数据为 LARRY 姐妹克隆研究第三个实验的 G-CSF、M-CSF 两个持续培养臂：D2 分培养前的共同起点 RNA，D4、D6 同条码细胞群体。面板取 128 个基因（选自排除全部 143 个评价克隆后的另一批 D2 细胞）。设计为五个外折、每折独立运行 30 轮逐次开发（开环与同预算直达各自 30 次候选比较，合计 300 次实际改变开发预测），全部折配置先冻结再重拟合外测。指标为 44 个留出克隆的 D6 双臂表达差 RMSE（群体等权，越低越好）与按克隆配对的误差差及描述性 95% 区间；另用 MCF10A 两个留出实验重复（16 个面板、96 个窗口组、9,216 个轨迹×窗口组实例）分解持续起点特征与首段预测变化的误差来源。

**核心确认与谱系生成（2026-12-04-core-confirm）。** 研究把「同一谱系生成一群可能的后代」接在群体状态生成端：上游给出单后代命运概率 \(p\)，训练克隆提供后代组成与权重，形成命运共现参考 \(K\)，解对称缩放 \(s\odot(Ks)=p\) 得到联合表 \(Q=\mathrm{diag}(s)K\mathrm{diag}(s)\)，每一行之和严格等于原边际。设计与评价覆盖：CellTag-multi（525 个克隆符合测量条件，按预先散列划分 304 训练/221 留出）、Biddy 重编程 D9/D12→D28（32/50 个可验证克隆）、LARRY G-CSF/M-CSF（27/65 个克隆）、iEP 双向跨培养（157/105 个克隆）、原生 LatentWorld 接口 11 折；另有三后代/四后代事件、两三个不同测序文库的严格版本、跨研究模板迁移与「世界模型核心预测能力」的链接价值审计。主指标为每个留出克隆等权的两后代联合负对数似然（NLL，越低越好），辅助指标为两后代落入相同命运的比例（同命率）与四后代全同终态的 Brier 损失（越低越好）；全部区间按留出克隆重采样，是描述性区间。

**正式预训练语料（2026-12-04-pretrain-corpora）。** 本包交付 Stage 1A/1B 的数据构建与读取验收：正式静态包纳入 12 项研究、共 212.30 GB 源 H5AD（训练来源 202.84 GB），索引为 13,366,898 个细胞、418,684 个群体袋（训练 10 项/12,795,355 细胞/400,775 袋；验证 1 项/325,665/10,202；测试 1 项/245,878/7,707），统一 2,048 个有序人类 Ensembl 基因；正式时序包覆盖 Cuomo 48/12/18 与 Jerber 59/35/25 条轨迹，合计 197 条轨迹、460 条相邻转移、35,602 个实测细胞。PILOT 小套为 570,653,067 字节、静态 66,290 细胞与 40 条时序轨迹。评价量是数据验收而非模型性能：每份源文件字节数、原始观测行数与索引核对，以及每项研究抽样细胞的归一化表达复算最大绝对差（静态 2.39e−7、时序 2.71e−7）。

## 关键结论与可比数值

以下数字均取自各实验包的 REPORT 或其证据 JSON；表头给出条件、留出单位与样本量，方向以箭头标注。不同表使用了不同的表达单位与标准化，跨表不得直接比较。

| 指标（方向） | 数据、留出单位与样本量 | 数值（原文有效位） | 证据 |
|---|---|---|---|
| 综合 RMSE ↓（64 基因逐快照标准化） | Cuomo/Jerber，102/40/24 独立供体，2 种子，100 次更新（左）；同口径 30 轮检验（右） | 低秩 16 维 0.10795/0.10468；最佳直接岭 0.10247/0.09631；生产 Transformer 0.14976/0.13993；原生 0.12424/0.14157。30 轮：第 10 轮融合 0.09690/0.10309；直接终点岭 0.14140/0.09631；直接位移岭 0.10247/0.11038 | [architecture/REPORT.md](2026-12-02-core-integration/architecture/REPORT.md) · [three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) |
| 分支差 RMSE ↓ | GSE100521 12 供体逐人留出、512 探针、IL4−IL10；另 4 个最终留出供体（左）。WOT 2 培养×3 端点（右） | 零差 0.79073；训练平均分支差 0.38648；正确/错配同期参照 0.35111/0.39099；4 留出供体 0.74218/0.33090。WOT：零差 0.33720；训练参照 0.11719；预测中态 0.11886；实测中态重启 0.11802 | [branch.json](2026-12-02-three-tests/branch.json) |
| D6 双臂差 RMSE ↓（克隆/供体等权） | LARRY 44 个留出克隆、5 外折、128 基因、30 轮（左）。GSE100521 12 留出供体、72 末动作对、256 共同探针（右） | 开环 0.70125；几何中位响应 0.69987；训练算术平均 0.70122；同预算直达 0.70379；相对上一轮配对差 −0.00492 [−0.00814, −0.00211]。十轮：训练平均响应 0.49066；十轮直达 0.49918；十轮两阶段 0.50129 | [clone/scores.json](2026-12-02-world30/clone/scores.json) · [TRIALS.md](2026-12-02-v4-integration/TRIALS.md) |
| 未来 RNA RMSE ↓ | 果蝇 96 基因、2 个留出文库×3 种子×3 跨度（270 个逐组分数） | 仅 RNA 群体转移 0.48969；加零锚点 ATAC+真实图+共同窗 0.49877；随机图+共同窗 0.50294；训练集最后窗 RNA 均值 0.40086；跨模态检索三种子各 4/5 | [unpaired-training/REPORT.md](2026-12-02-unpaired-training/REPORT.md) · [scores.json](2026-12-02-unpaired-training/scores.json) |
| 生产模型 RMSE ↓（预训练基因尺度） | Jerber，7 个留出供体，D11→D30 与 D11→D30→D52 | 开环 1.11060/1.05841；沿用实测 D11 0.63462/0.71392；同输入直接岭 0.29411/0.25647；事后实测起点加回解码变化 0.60186/0.58917；起点解码误差 1.12798 | [production/REPORT.md](2026-12-02-core-integration/production/REPORT.md) |
| 两后代联合 NLL ↓（克隆等权） | CellTag 221；Biddy D9 32、D12 50；LARRY G-CSF 27、M-CSF 65 | CellTag 3.04801（独立 3.14127、随机效应 3.07952、经验配对 3.05486）；Biddy D9 1.52841（独立 1.58114、随机效应 1.56564）；Biddy D12 1.34230（独立 1.39727）；LARRY G-CSF 1.95373；M-CSF 0.62686（随机效应 0.62303 更优） | [biology/REPORT.md](2026-12-04-core-confirm/biology/REPORT.md) · [lineage-review.md](2026-12-04-core-confirm/identification/lineage-review.md) |
| 同命率 ↑ | CellTag 221 个留出克隆、两后代 | 实测 43.31%；固定边际独立抽样 24.78%；生成状态 41.65% | [core-confirm/REPORT.md](2026-12-04-core-confirm/REPORT.md) |
| 原生接口两后代 NLL ↓ | CellTag 221；Biddy D9 32；Biddy D12 50 | 独立→联合：3.31683→3.17639；1.84607→1.75970；1.66106→1.54233；可调 Dirichlet 混合 3.17569/1.73613/1.53417 | [native/scores.json](2026-12-04-core-confirm/native/scores.json) |
| 四后代全同终态 Brier ↓ | CellTag 146；LARRY M-CSF 35、G-CSF 14；Biddy D9 26、D12 39 个克隆 | 固定生成器 0.14363/0.14392/0.34566/0.25616/0.22609；前四行中更简单的过度离散模型至少有一种配置更优 | [sisters/REPORT.md](2026-12-04-core-confirm/sisters/REPORT.md) |
| 预训练语料与验收 | 12 项研究静态包；正式时序包 | 212.30 GB（训练 202.84 GB）；12,795,355/325,665/245,878 个细胞与 400,775/10,202/7,707 个袋；197 条轨迹/460 条相邻转移/35,602 个实测细胞；表达复算最大差 2.39e−7（静态）、2.71e−7（时序） | [FORMAL.md](2026-12-04-pretrain-corpora/FORMAL.md) · [large_verification.json](2026-12-04-pretrain-corpora/receipts/large_verification.json) · [temporal_verification.json](2026-12-04-pretrain-corpora/receipts/temporal_verification.json) |

## 对照、负结果与更正

1. **正式模型能连续运行，但绝对预测落后于简单基线。** 原说法：正式模型可用起点 RNA 与实际时长预测真实未来，从而支撑「可复用转移」的结论。依据：Jerber 7 个留出供体中，D11→D30 与 D11→D30→D52 的开环 RMSE 为 1.11060/1.05841，沿用实测 D11 为 0.63462/0.71392，同输入直接岭为 0.29411/0.25647；实测 D11 在该解码器上的起点重建误差已达 1.12798，事后「保留实测起点并加回解码位移」虽降到 0.60186/0.58917，但未改变默认输出（[production/REPORT.md](2026-12-02-core-integration/production/REPORT.md) 第 19–28 行）。当前说法：能连续运行与预测优于直接模型必须分别验收；当前瓶颈定位在跨域解码与中间态两个独立问题。
2. **非配对 ATAC 未提高跨阶段推演。** 原说法：独立采集的 ATAC 可约束状态转移并提高未来预测。依据：接收原实验中仅 RNA 训练的两步 RMSE 为 0.48969，真实启动子图＋ATAC 为 0.49877，错图/错窗为 0.50294/0.50303；同期 ATAC 检索三种子各命中 4/5；生产 Transformer 复验中真实窗与错窗的同期 ATAC 误差为 0.17143/0.22072，而两步未来 RNA 误差为 0.49326/0.49315（[unpaired-training/REPORT.md](2026-12-02-unpaired-training/REPORT.md) 第 5、49、67 行；[state/UNPAIRED.md](2026-12-02-core-integration/state/UNPAIRED.md) 第 3、7 行）。当前说法：证据支持用非配对 ATAC 定位群体所处阶段与训练期群体监督，不支持把正确 ATAC 对应设为动力学必需输入。
3. **等价转移反例：约束更强不等于恢复唯一机制。** 原说法：满足训练观测与真实 ATAC 约束即可识别唯一转移。依据：同一参考转移下，线性规划显示训练输出完全相同的替代解；RNA 约束下最大分量可行区间宽 25.20–37.59 个百分点，真实 ATAC 约束收窄到 1.81–16.97，随机图也能收窄到 1.94–8.50；在 exp10、种子 29 的具体留出起点上，同一分量仍可为 21.15% 或 38.12%（[unpaired-training/REPORT.md](2026-12-02-unpaired-training/REPORT.md) 第 75–83 行；[operator_bounds.json](2026-12-02-unpaired-training/operator_bounds.json)）。当前说法：「约束更强、预测更准、恢复真实机制」是三个需独立检验的结论；目前只能报告给定起点的可行预测范围。
4. **误差归因结论反转：瓶颈在未来隐状态而非解码。** 原说法：校准解码器可缩小未来终点误差。依据：Jerber 分阶段校准把实测快照重建误差从 0.09197 降到 0.06105，同一校准解码器读实测终点编码为 0.04931，但读冻结转移预测的编码仍为 0.11664；Jerber 直接终点岭 0.09631 仍优于第 10 轮模型 0.10309。Cuomo 则相反：低秩开环与直接位移有互补信息，开发选定的融合为 0.09690，优于直接位移岭 0.10247（[three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) 第 21–47 行；[direct_control.json](2026-12-02-three-tests/direct_control.json)）。当前说法：两个数据集的相反排序不支持全面替换原模型；应优先保住可转移的变化信息。
5. **预测中态不足以选择第二个动作。** 原说法：预测的中间态携带分支信息，可用于决定下一动作。依据：WOT 中预测中态 0.11886 与同输入直接模型 0.11886 在给定线性形式下逐坐标相等；GSE140802 八个留出克隆中，正确预测中态平均 RMSE 0.68910 反而高于其他克隆预测中态 0.68046，仅四条使用自身预测中态更准，开环仅三条优于直接法、平均多 0.00540；v4 十轮两阶段在 12 供体为 0.50129、44 克隆为 0.70911，均高于训练共同响应 0.49066/0.70122，三项预定验收全未达到，且 GSE100521 严格末动作对为 0（[three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) 第 60–68、85、133 行；[TRIALS.md](2026-12-02-v4-integration/TRIALS.md) 第 3、28–41 行；[v4-integration/REPORT.md](2026-12-02-v4-integration/REPORT.md) 第 12、20 行）。当前说法：真实实测中态有价值（0.6064 对错换 0.7212），但当前从起点预测的中态尚未稳定保住分支所需信息；不能据此选择最合适动作或功能疗效。
6. **30 轮改进相对强常量基线不显著，且首段增量错换会产生假阳性。** 原说法：30 轮共享转移开环改进可部署的 D6 预测。依据：相对上次开环 0.70618 的配对差为 −0.00492 [−0.00814, −0.00211]，但相对几何中位共同响应 0.69987，开环 0.70125 高 0.00139 [−0.00024, +0.00304]；人为强制所有克隆进入同一 D4 中态仍可得到「本人相对错换」的 −0.00497，而保留本人两臂平均、只交换臂间差时正确配回反而略高（[clone/REPORT.md](2026-12-02-world30/clone/REPORT.md) 第 3、23、27 行；[world30/REPORT.md](2026-12-02-world30/REPORT.md) 第 21–27 行）。当前说法：证据只支持相对较弱前一轮模型的改进，不支持个体化验收。
7. **谱系联合生成模块的收益有边界。** 原说法：保留同一克隆共享的命运组成可普遍改善多个后代的联合预测。依据：CellTag 与 Biddy D9 相对随机效应基线显著（配对差 −0.03151 [−0.05029, −0.01499] 与 −0.03723 [−0.07331, −0.00721]），但相对经验配对表的区间均跨零；LARRY M-CSF 上本模块 0.62686 落后于随机效应 0.62303；三后代与四后代没有超出二阶关系的增益（CellTag 三后代 4.42615 对同全部两两矩的最大熵 4.42652；四后代中更简单的过度离散模型在前四行至少一种配置更优）；跨研究直接搬模板的改善区间均跨零；iEP R1 上经验 IPF 反而有可分辨优势（+0.00602 [+0.00141, +0.01094]）（[biology/REPORT.md](2026-12-04-core-confirm/biology/REPORT.md) 第 25–33、39–51、61–70 行；[sisters/REPORT.md](2026-12-04-core-confirm/sisters/REPORT.md) 第 15–23 行）。当前说法：已确认的精度收益主要来自两后代关系；任意数量可生成是数学性质，不是已证实的精度优势。
8. **「世界模型核心预测能力」验收明确未通过。** 原说法：冻结读出可以用测到的中态链接来显著改进真实未来 RNA 预测。依据：池均值实验里 Cuomo 共享先验 0.31542 对仅起点 0.31415、Jerber 0.12146 对 0.10837，均未胜出；真实未来区间分数仍由仅起点模型领先（Cuomo 2.4545、Jerber 2.3209），模型对应的不确定性只占真实未来误差的一部分（[identification/REPORT.md](2026-12-04-core-confirm/identification/REPORT.md) 第 3、9、36 行）。当前说法：该算法只能作为「针对特定未来读出的链接价值评估」；能精确缩小链接歧义的几何界，但不改善真实预测。
9. **正式预训练只是数据交付，收益未验证。** 原说法：200 GB 级静态 RNA 语料会为预训练带来收益。依据：本包第 72 行明确「本次交付目标为数据构建」；正式静态包已完成 12 份来源落盘、全量索引与分划分读取测试，但没有运行 Stage 1A/1B 正式训练，也没有与不同预训练规模做相同时序划分的比较；200 GB 以上静态 RNA 的收益「仍需用相同时序划分、不同预训练规模的模型直接比较」（[FORMAL.md](2026-12-04-pretrain-corpora/FORMAL.md) 第 3、7、57、72 行）。当前说法：只报告数据验收（13,366,898 个细胞、418,684 个群体袋、表达复算最大差 2.39e−7），不主张模型收益。
10. **ATAC 在不同实验间结论相反，按各自范围保留。** 一位留出造血供体上，加入同核 ATAC 使 D3/D7 RNA 误差从 0.15243/0.21003 改善到 0.14686/0.19330（[ATAC-ablation.md](2026-12-04-pretrain-corpora/receipts/ATAC-ablation.md) 第 3 行）；但在 GSE305370 四供体 D2/D3/D7 三时距等权上，源 RNA 均值 0.15762、加 RNA 组成 0.15824、再加本人起始 ATAC 0.15839，反而逐级变差，且 3/4 人「正确供体 ATAC 优于其他供体 ATAC」但仅 1/4 人优于完全不使用 ATAC（[three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) 第 118–127 行）。两者实验、模型与观测单位不同，不能互相外推；正式包据此选择只取 RNA，并称两项外部药面板未显示一致优势。
11. **数字/口径冲突与易混点（单列，不合并取舍）：**
    - **(a) 同一 12 供体干预数据的分支差 RMSE 出现 0.38648 与 0.49066。** 前者是 IL4−IL10 主对比、全部 12 人逐人留出、每折重选 512 探针（[three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) 第 66 行；[branch.json](2026-12-02-three-tests/branch.json) `primary_loo.mean`）；后者是 72 个末动作对、每折 8 位训练供体、256 个共同探针、回放冻结研究预测（[TRIALS.md](2026-12-02-v4-integration/TRIALS.md) 第 30 行）。两者任务定义与评价集合不同，都保留，不得互相替换。
    - **(b) 同一 CellTag「同边际」强基线出现 3.07952 与 3.08237。** 前者是随机截距混合基线（[core-confirm/REPORT.md](2026-12-04-core-confirm/REPORT.md) 第 19 行，数值出自 [identification/lineage-review.md](2026-12-04-core-confirm/identification/lineage-review.md) 第 33 行）；后者是统一离散度 Dirichlet（[biology/REPORT.md](2026-12-04-core-confirm/biology/REPORT.md) 第 29 行；[scores.json](2026-12-04-core-confirm/biology/scores.json) 第 405 行）。主报告采用更强的随机效应基线，子报告表采用统一离散度，二者不是同一个对照。
    - **(c) 同一 15 克隆 D4 子集出现 0.66973/0.65748 与 0.68595/0.67023。** 前者来自 30 轮模型的预测中态与「实测 D4 经同一共享转移重启」（[clone/REPORT.md](2026-12-02-world30/clone/REPORT.md) 第 21 行）；后者来自 v4 十轮的部署读出与「真实 D4→D6 独立岭读出」（[TRIALS.md](2026-12-02-v4-integration/TRIALS.md) 第 46 行）。模型与读出不同，不能相减。
    - **(d) 同一外部成脂外测表出现两个「直接法」数值。** 核岭直达为 0.5806/0.4764（[transport/REPORT.md](2026-12-04-core-confirm/transport/REPORT.md) 第 36–37 行），岭直达为 0.5785/0.4762（[core-confirm/REPORT.md](2026-12-04-core-confirm/REPORT.md) 第 45 行）；两者分别对应 [external-summary.json](2026-12-04-core-confirm/transport/external-summary.json) 的 `kernel` 与 `ridge` 两行，命名相近但并非同一模型。
    - **(e) 同一 Jerber D11→D52 开环在两张表出现 1.05841 与 0.12137。** 前者是生产模型在预训练基因尺度上的误差（[production/REPORT.md](2026-12-02-core-integration/production/REPORT.md) 第 21 行），后者是低秩架构在 64 基因逐快照标准化后的综合误差（[architecture/REPORT.md](2026-12-02-core-integration/architecture/REPORT.md) 第 35 行）。两者标准化不同，跨表比较会得出错误结论。

## 限制与未决

- **核心预测能力验收未通过。** 链接价值审计明确写出「世界模型核心预测能力的验收未通过」；正式生产入口的绝对表达预测落后于持久性与直接岭，起点解码误差已大于模型误差（[identification/REPORT.md](2026-12-04-core-confirm/identification/REPORT.md) 第 3 行；[production/REPORT.md](2026-12-02-core-integration/production/REPORT.md) 第 28 行）。
- **正式预训练只完成数据交付。** 12 项研究、212.30 GB 静态包与 197 条轨迹的时序包均通过读取与表达复算验收，但 Stage 1A/1B 的正式训练、留出指标与「200 GB 级语料的收益」尚未报告；PILOT 小套的静态验证/测试供体 TSP4、TSP5 均进入正式静态训练，旧小套划分的分数不再适用（[FORMAL.md](2026-12-04-pretrain-corpora/FORMAL.md) 第 44、57、72 行）。
- **证据多为群体均值与回顾性内部验证。** 同一研究的不同时点、培养臂、技术重复与子集不构成独立生物学重复；LARRY、CellTag、Biddy 等数据在多个实验包中重复使用；GSE100521、Cuomo、Jerber 的相关测试分量此前已用于开发；44 个克隆与 15 个克隆、221 个留出克隆等数字建立在不同观测条件上（[three-tests/REPORT.md](2026-12-02-three-tests/REPORT.md) 第 137 行；[v4-integration/REPORT.md](2026-12-02-v4-integration/REPORT.md) 第 24、31 行）。
- **表达单位与标准化不同，禁止跨表比较。** 同一对象在报告中有「64 基因逐快照内标准化」「预训练基因尺度」「原始 log1p(CP10k) 归一化表达」「ERK-KTR 核内/全图荧光比自然对数」等口径；本报告已逐表标注来源，未做换算（[core-integration/REPORT.md](2026-12-02-core-integration/REPORT.md) 第 35、48 行；[world30/external/REPORT.md](2026-12-02-world30/external/REPORT.md) 第 7 行）。
- **覆盖面有限。** 药物只覆盖 sci-Plex3 的单药留出与 A549 的一个板对、5 个新药；持续暴露只检验同药同剂量续推，换药、撤药、颠倒顺序与功能终点均未测量；干预分支只覆盖 GSE100521 的 12 位供体与两对动作，预测中态用于选择的验证为零（[core-integration/REPORT.md](2026-12-02-core-integration/REPORT.md) 第 60 行；[TRIALS.md](2026-12-02-v4-integration/TRIALS.md) 第 45 行）。
- **多模态与空间仅训练期辅助。** 非配对 ATAC 只有单一物种、单一研究、三个已知 ATAC 窗；空间/多模态结论不含空间未来、动作或干预时钟；果蝇两个留出文库共享同一份 ATAC 参照，不能当独立生物学重复（[unpaired-training/REPORT.md](2026-12-02-unpaired-training/REPORT.md) 第 69、96–98 行）。
- **生成端未建模的过程。** 谱系模块要求共同祖先可界定、给定终点时间与群体规模；未检验克隆消失、细胞总数、个体命运因果机制；任意数量后代的生成是数学性质，已确认精度收益主要来自两后代关系；跨实验室复现仍需独立验证（[core-confirm/REPORT.md](2026-12-04-core-confirm/REPORT.md) 第 39 行）。

## 事实覆盖表

| 关键事实 | 本报告位置 | 原始依据（相对路径） |
|---|---|---|
| 十轮低秩模型 0.10795/0.10468，直接岭 0.10247/0.09631 | 关键结论表第 1 行 | `2026-12-02-core-integration/architecture/REPORT.md` |
| 非配对 ATAC 使两步未来 RNA 从 0.48969 升到 0.49877 | 对照第 2 条 | `2026-12-02-unpaired-training/REPORT.md` |
| 等价转移下同一分量仍可为 21.15% 或 38.12% | 对照第 3 条 | `2026-12-02-unpaired-training/operator_bounds.json` |
| LARRY 44 克隆开环 0.70125，几何中位响应 0.69987 | 关键结论表第 3 行 | `2026-12-02-world30/clone/scores.json` |
| 12 供体分支差 0.38648（30 轮）与 0.49066（v4）的口径冲突 | 对照第 11(a) 条 | `2026-12-02-three-tests/branch.json` |
| CellTag 两后代联合 NLL 3.04801 对随机效应 3.07952 | 关键结论表第 6 行 | `2026-12-04-core-confirm/biology/scores.json` |
| 正式静态包 212.30 GB、13,366,898 细胞与 418,684 群体袋 | 关键结论表第 10 行 | `2026-12-04-pretrain-corpora/receipts/large_verification.json` |

## 复核入口

以下链接均相对本报告所在目录，均为现行实验包内的报告、协议与结果文件。

**实验包 1：首版核心合并（2026-12-02-core-integration）**
- [REPORT.md](2026-12-02-core-integration/REPORT.md) · [USAGE.md](2026-12-02-core-integration/USAGE.md)
- 架构：[architecture/REPORT.md](2026-12-02-core-integration/architecture/REPORT.md) · [architecture/PROTOCOL.md](2026-12-02-core-integration/architecture/PROTOCOL.md) · [architecture/test.json](2026-12-02-core-integration/architecture/test.json)
- 生产与药物：[production/REPORT.md](2026-12-02-core-integration/production/REPORT.md) · [production/PROTOCOL.md](2026-12-02-core-integration/production/PROTOCOL.md) · [production/artifacts/evaluation.json](2026-12-02-core-integration/production/artifacts/evaluation.json) · [drug/REPORT.md](2026-12-02-core-integration/drug/REPORT.md) · [drug/PROTOCOL.md](2026-12-02-core-integration/drug/PROTOCOL.md) · [drug/scores.json](2026-12-02-core-integration/drug/scores.json)
- 辅助模态：[state/REPORT.md](2026-12-02-core-integration/state/REPORT.md) · [state/UNPAIRED.md](2026-12-02-core-integration/state/UNPAIRED.md) · [state/motif-results.json](2026-12-02-core-integration/state/motif-results.json)

**实验包 2：三十轮检验（2026-12-02-three-tests）**
- [REPORT.md](2026-12-02-three-tests/REPORT.md) · [PROTOCOL.md](2026-12-02-three-tests/PROTOCOL.md) · [REMOTE-ARTIFACTS.md](2026-12-02-three-tests/REMOTE-ARTIFACTS.md)
- 结果：[codec.json](2026-12-02-three-tests/codec.json) · [direct_control.json](2026-12-02-three-tests/direct_control.json) · [branch.json](2026-12-02-three-tests/branch.json) · [clones.json](2026-12-02-three-tests/clones.json) · [clone-exchange.json](2026-12-02-three-tests/clone-exchange.json) · [increments.json](2026-12-02-three-tests/increments.json) · [multiome-test.json](2026-12-02-three-tests/multiome-test.json) · [unit-contrasts.json](2026-12-02-three-tests/unit-contrasts.json)

**实验包 3：非配对多模态（2026-12-02-unpaired-training）**
- [REPORT.md](2026-12-02-unpaired-training/REPORT.md) · [PROTOCOL.md](2026-12-02-unpaired-training/PROTOCOL.md)
- 结果：[scores.json](2026-12-02-unpaired-training/scores.json) · [operator_bounds.json](2026-12-02-unpaired-training/operator_bounds.json) · [catalog.json](2026-12-02-unpaired-training/catalog.json) · [panel.json](2026-12-02-unpaired-training/panel.json) · [verification.json](2026-12-02-unpaired-training/verification.json)

**实验包 4：v4 正式入口（2026-12-02-v4-integration）**
- [REPORT.md](2026-12-02-v4-integration/REPORT.md) · [PROTOCOL.md](2026-12-02-v4-integration/PROTOCOL.md) · [TRIALS.md](2026-12-02-v4-integration/TRIALS.md) · [REMOTE.md](2026-12-02-v4-integration/REMOTE.md)
- 结果：[scores.json](2026-12-02-v4-integration/scores.json) · [donor-controls.json](2026-12-02-v4-integration/donor-controls.json) · [verification.json](2026-12-02-v4-integration/verification.json)

**实验包 5：世界模型 30 轮（2026-12-02-world30）**
- [REPORT.md](2026-12-02-world30/REPORT.md) · [SWAP.md](2026-12-02-world30/SWAP.md)
- 克隆：[clone/REPORT.md](2026-12-02-world30/clone/REPORT.md) · [clone/PROTOCOL.md](2026-12-02-world30/clone/PROTOCOL.md) · [clone/scores.json](2026-12-02-world30/clone/scores.json) · [clone-verification.json](2026-12-02-world30/clone-verification.json)
- 外部与自然：[external/REPORT.md](2026-12-02-world30/external/REPORT.md) · [external/PROTOCOL.md](2026-12-02-world30/external/PROTOCOL.md) · [external/scores.json](2026-12-02-world30/external/scores.json) · [natural/PROTOCOL.md](2026-12-02-world30/natural/PROTOCOL.md) · [natural/scores.json](2026-12-02-world30/natural/scores.json)

**实验包 6：核心确认与谱系生成（2026-12-04-core-confirm）**
- [REPORT.md](2026-12-04-core-confirm/REPORT.md)
- 谱系生成：[biology/REPORT.md](2026-12-04-core-confirm/biology/REPORT.md) · [biology/PROTOCOL.md](2026-12-04-core-confirm/biology/PROTOCOL.md) · [biology/scores.json](2026-12-04-core-confirm/biology/scores.json) · [transport/REPORT.md](2026-12-04-core-confirm/transport/REPORT.md) · [transport/PROTOCOL.md](2026-12-04-core-confirm/transport/PROTOCOL.md) · [transport/external-summary.json](2026-12-04-core-confirm/transport/external-summary.json)
- 识别与原生：[identification/REPORT.md](2026-12-04-core-confirm/identification/REPORT.md) · [identification/PROTOCOL.md](2026-12-04-core-confirm/identification/PROTOCOL.md) · [identification/lineage-review.md](2026-12-04-core-confirm/identification/lineage-review.md) · [native/REPORT.md](2026-12-04-core-confirm/native/REPORT.md) · [native/PROTOCOL.md](2026-12-04-core-confirm/native/PROTOCOL.md) · [native/scores.json](2026-12-04-core-confirm/native/scores.json)
- 补充：[sisters/REPORT.md](2026-12-04-core-confirm/sisters/REPORT.md) · [clock/REPORT.md](2026-12-04-core-confirm/clock/REPORT.md)

**实验包 7：正式预训练语料（2026-12-04-pretrain-corpora）**
- [FORMAL.md](2026-12-04-pretrain-corpora/FORMAL.md) · [PILOT.md](2026-12-04-pretrain-corpora/PILOT.md)
- 回执：[receipts/large_verification.json](2026-12-04-pretrain-corpora/receipts/large_verification.json) · [receipts/temporal_verification.json](2026-12-04-pretrain-corpora/receipts/temporal_verification.json) · [receipts/transfer-status.json](2026-12-04-pretrain-corpora/receipts/transfer-status.json) · [receipts/large-static-index.json](2026-12-04-pretrain-corpora/receipts/large-static-index.json) · [receipts/ATAC-ablation.md](2026-12-04-pretrain-corpora/receipts/ATAC-ablation.md)

## 实验包清单

| 实验包 | 回答的问题 | 入口 |
|---|---|---|
| `2026-12-02-core-integration` | 首版核心合并与十轮架构实验 | [REPORT](2026-12-02-core-integration/REPORT.md) |
| `2026-12-02-three-tests` | 三项研究的三十轮检验 | [REPORT](2026-12-02-three-tests/REPORT.md) |
| `2026-12-02-unpaired-training` | 非配对多模态细胞能为世界模型学到什么 | [REPORT](2026-12-02-unpaired-training/REPORT.md) |
| `2026-12-02-v4-integration` | v4.0.0 整合与十轮实验 | [REPORT](2026-12-02-v4-integration/REPORT.md) |
| `2026-12-02-world30` | 30 轮后世界模型能从同一起点推演到哪里 | [REPORT](2026-12-02-world30/REPORT.md) |
| `2026-12-04-core-confirm` | 同谱系后代的联合命运生成 | [REPORT](2026-12-04-core-confirm/REPORT.md) |
| `2026-12-04-pretrain-corpora` | 正式 RNA 预训练与时序微调数据集 | [REPORT](2026-12-04-pretrain-corpora/FORMAL.md) |
