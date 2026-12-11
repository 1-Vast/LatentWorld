# 时间与群体动力学

**2026-12-11，脉冲是否需要读取预测状态。** 四个真实日期的未见顺序上，稳定的反馈递推优于自己的纯二阶展开，仍落后于原七维时间核。外部数据继续由加性预测领跑。[稳定性、真实顺序、同一保存态和复算](2026-12-11-feedback-order-flow/REPORT.md)

**2026-12-11，固定连续生成元的 Flow Matching 对照。** 用同一组实测逐分钟读出建立物理路径速度监督，四个源日期和四个外部日期的长程总体结果仍由积分端点领跑。延迟动作校准改善短时但未稳定迁移到多步事实曲线。[评估与复算](2026-12-11-measured-bridge-flow/REPORT.md)

**2026-12-11，首末药之间的共同无药中段。** 真实三段四角中整档留出共同中段，收缩流双差 RMSE 为 0.30630，同容量直接时钟为 0.13316。对数与算术光度给出的幅度趋势不同。保留分支对照和按物理时钟分组，暂撤固定收缩。[中段时距、读出和状态回放](2026-12-11-held-recovery-generator/BRIDGE_RESULTS.md)

**2026-12-11，留出真实时距。** 乳腺癌球体只训练四天窗时，真实三天与七天比错钟更准；换用三天窗训练后，两个体系反向。日均增长率随一周内的培养阶段变化。[实测时距与错钟对照](2026-12-11-held-duration/REPORT.md)

本主题回答两个相连的问题：细胞世界模型怎样表示时间（采样日历、实际时长、RNA 推断的进度），以及群体状态能否沿真实时程被学习并推进。证据来自八个实验包，覆盖起始阶段未知、间隔不规则、外部时间序列、多模态进度、DynaVelo 式潜起点、群体配对与共享群体流，评分对象为留出群体的真实未来 RNA 或分布距离。稳定结论是：完整起点与显式时长能接入研究原型，时间证据可缩小起点歧义；但在已测面板上，直接预测、阶段均值与简单强基线仍须同时报告，尚无结果支持把潜时间当作已识别的生物时钟。

## 研究问题与实验设计

**时间表示与未知起点（2026-12-02-time-model、2026-12-02-time-core/missing、2026-12-02-time-adapter、2026-12-02-latent-time10）。** 2026-12-02-time-model 在计算前冻结十轮协议：同一协议内用训练实测日均值构成分段线性参考，保留起点相对参考的完整残差，按实际时长推进并衰减残差；Cuomo（4 个实测日、256 基因，拟合 44 条、开发 18 条、留出 18 条群体历史，最终来自三个留出培养实验）与 Jerber（三个实测日、247 基因，拟合 114 条、开发 29 条、留出 7 条，七位留出供体）各自拟合、共用选型，综合开发指标改善至少 0.2% 才保留。另有 GSE115943 的 Dox、2i、serum 三协议，以 C1 拟合参考、C2 实测起点开环最多四步，分完整日程、缺窗、截尾三档评分。2026-12-02-time-core/missing 独立复算并推进同一问题：起点采样日完全隐藏时比较最近训练阶段、连续曲线位置分布、历史 Beta 头与已知起始日，另设约一半缺失、晚期缺失、统一中位步长与真实时长加倍对照。2026-12-02-time-adapter 把同一转移扩为六类可见信息（真实时点、RNA 支持的候选起点、只有相邻群体与真实时差、只有阶段顺序、单快照加根证据、纯静态分布），并在原生冻结 Transformer 上对每个候选日程分别初始化状态、按实测小时推进、以 RNA 后验加权。2026-12-02-latent-time10 的主实验隐藏 D0/D1、给出两段各 24 小时，比较阶段后验、连续相位与完整起点残差。

**实际时长与连续动力学（2026-12-02-time-core/clock、…/ode、…/bottleneck）。** clock 子包用物理小时构造小样本群体转移（64 基因，Cuomo 拟合 33 条、开发 18 条、留出 18 条历史，Jerber 同样依次为 95、27、7 条，1–3 步或 1–2 步按组等权），并做同培养实验、同阶段的训练群体对应错换与预测中态坐标交换。ode 子包用两支 8 维神经向量场加 RK4 学习连续场，十轮共 40 次拟合、两种子，与直接岭、核岭、阶段均值及前一阶段实测重启比较。bottleneck 子包沿冻结生产模型逐层定位误差（Jerber 拟合 117 条、验证 26 条、测试 7 条；sci-Plex3 A549 为 84、5、10 条），并另用 120 步预算重训带起始历时的原生长转移。2026-12-02-time-model 的外部检验把实际间隔与强制中位步长对照，覆盖 2i 与 serum 中 6、12 小时的不规则时距。

**潜时间与外部时间序列（2026-12-02-latent-time10 主实验、…/external、…/circadian）。** 主实验以 33 条训练历史学习阶段时钟与 15 维潜转移，开发接受第 1、4、7、9 轮，留出三个培养实验的 36 个查询。随后把同一配置推到 WOT 三个培养条件（C1 训练、C2 终点严格晚于训练截止日，18、24、24 个查询）与两个独立人类血液队列：V1 为同芯片 22 人、总时距 7.783–8.300 小时，V3 为 RNA-seq 11 人、间隔固定 4 小时，按受试者等权 RMSE 与配对自助区间评价；另用 100 套列置换检验连续相位的特异性，并把两步走与一次性直达的算子乘积拆开。

**多模态进度来源（2026-12-02-modal-clock-server）。** 在 scTIE（GSE223041，7 个制备各 1,024 核、7,168 条码）上以 D2-1、D2-2、D4-1 训练，从 D4-2 或 D2-3 开环，两个独立 D6 样本只评分。主实验比较纯 RNA、RNA 加潜在进度、仅训练期使用区域 ATAC 或 motif（部署只读 RNA）、起点实测区域 ATAC 或 motif，以及各自的样本内错配；探索性转移对照把输出限制在训练 D4 细胞支撑内。另一支在 Cuomo、Jerber 上比较 Beta 进度特征、同维随机非线性 RNA 特征、阶段均值与直接终点预测。

**DynaVelo 式起点与进度（2026-12-03-dynavelo-pilot）。** 按 DynaVelo“同快照反推潜起点、以 Beta 分布给潜时间、沿共享向量场积分”的路线做两项试跑。paired 版在 scTIE 上训练真配对 RNA 与 motif，以遮蔽的 64 个基因群体表达评分，并做固定时钟换潜起点、固定潜起点换时钟、训练期辅助模态三组消融；native 版在 v4 原生转移上以 Jerber 七位留出供体比较同预算终点微调、实测位移监督、路径一致性与共同输出偏移校准。两版都只用于自然分化，不读取任何动作分支。

**群体动力学可学习性（2026-12-02-joint-dynamics）。** 神经递推支在 Cuomo 18 个留出群体上只输入 D0、把预测 D1 送回同一转移接口后评价真实 D2，比较阶段边际与 0、15、59 组真实群体配对，并报告群体离散度与能量距离。双子空间 ODE 支沿用 Cuomo 的 44、18、18 条与 Jerber 的 114、29、7 条训练、开发、留出历史，做五项机制检验、两批十项开发改动与匹配遮罩对照。静态表示支比较 BMMC 四站点的同细胞 RNA→ADT 预测（2,400 训练、1,200 测试细胞）以及固定版本 Census 肝、肺静态主轴向 Cuomo 未来的迁移。功能读出支用 6 种已测药、91 个细胞系、20 个留三药折比较完整表达预测与一维功能方向。

**共享群体流（2026-12-06-shared-population-flow）。** 正式时序语料含 197 条轨迹、460 条边、2,048 个基因位置；Cuomo 为 18 位供体、3 个培养组，Jerber 为 25 位供体、2 个培养组。每来源独立拟合、共享指同来源内两段复用参数。R01–20 比较状态起流、条件高斯起流与同输入直达；R21–35 检验 RNA 阶段推断；R36–50 审计表达投影与时间组合；最后以 61 个重叠两步窗口、5 个培养组做三模块联合验证（固定 R09 配置、120 次更新）。

## 关键结论与可比数值

以下数字均取自各实验包的 REPORT 或其证据 JSON；表头给出条件、留出单位与样本量，方向以箭头标注。不同表、不同面板的 RMSE 与分布误差不得直接比较。

| 指标（方向） | 条件、留出单位与样本量 | 数值（原文有效位） | 证据 |
|---|---|---|---|
| 同日程交换实测起点，已知采样日 | Cuomo 三个留出培养实验、Jerber 七位留出供体；冻结转移与直达岭 | 冻结转移 0.26992→0.33197、0.11805→0.12272；直达岭 0.31756→0.32265、0.10814→0.13474 | [time-model/REPORT.md](2026-12-02-time-model/REPORT.md) |
| 未知起始日的定位方法（RNA RMSE ↓） | Cuomo、Jerber 留出；中点、两端锚、顺序监督、Beta 头、最近训练阶段 | Cuomo 0.36200、0.37032、0.27515、0.27684、0.26992；Jerber 0.14521、0.12068、0.11816、0.11804、0.11805 | [time-model/REPORT.md](2026-12-02-time-model/REPORT.md) |
| 缺窗起点：连续曲线分布对最近阶段（RNA RMSE ↓） | WOT Dox、2i、serum，C1 隔日缺采、C2 起点日隐藏；组合数 28、38、38 | 0.17611→0.14862、0.13198→0.11597、0.16824→0.15117；相对改善 15.6%、12.1%、10.1% | [missing/REPORT.md](2026-12-02-time-core/missing/REPORT.md) |
| 实际时长对强制中位步长（RNA RMSE ↓） | WOT C1 完整、C2 起点日已知；2i 与 serum 的 1–4 跳宏平均及第 4 跳 | 2i 宏 0.07643→0.06107，第 4 跳 0.06747→0.05829；serum 宏 0.12387→0.10249，第 4 跳 0.12531→0.10016 | [missing/REPORT.md](2026-12-02-time-core/missing/REPORT.md) |
| 小样本群体物理时钟（宏 RMSE ↓） | 64 基因，按培养实验/供体与跨度等权；Cuomo 的训练、开发、留出历史为 33、18、18 条，Jerber 为 95、27、7 条 | 旧 Compact 0.32304/0.15417；连续残差衰减 0.30326/0.15586；物理时间 0.30331/0.15289；带阶段参照直达岭 0.30770/0.13518 | [clock/REPORT.md](2026-12-02-time-core/clock/REPORT.md) · [comparators/REPORT.md](2026-12-02-time-core/clock/comparators/REPORT.md) |
| 群体对应与预测中态错换（宏 RMSE ↓） | 同培养实验/池、同阶段打乱训练对应（20 次重拟合）；交换中态携带的群体坐标 | 正确对应 0.30331/0.15289；错配中位 0.40521/0.20345；交换中态坐标 0.38879/0.17505 | [comparators/REPORT.md](2026-12-02-time-core/clock/comparators/REPORT.md) |
| 原生 Transformer 时间头与解码瓶颈（RNA RMSE ↓） | Jerber 七位留出供体、120 步重训；A549 72 小时 | D30 1.11060→1.11114、D52 1.05841→1.05814；直接岭 0.25647；预测潜态经共用解码器 0.34875，实测未来潜态 0.21554；两步潜态误差中阶段共享偏差占 84.8% 与 78.4% | [neural-clock/REPORT.md](2026-12-02-time-core/bottleneck/neural-clock/REPORT.md) · [bottleneck/REPORT.md](2026-12-02-time-core/bottleneck/REPORT.md) · [time-core/REPORT.md](2026-12-02-time-core/REPORT.md) |
| 连续向量场与耦合（留出 RMSE ↓） | Cuomo D3、Jerber D52 开环；十轮 40 次拟合、两种子，251 个参数 | R9 ODE 0.12552/0.09746；直接岭 0.11610/0.10776；同为 251 参数时耦合 0.10302→0.10833、0.12357→0.10610 | [ode/REPORT.md](2026-12-02-time-core/ode/REPORT.md) |
| 两步潜态对同配置直达（48 小时 RNA RMSE ↓） | Cuomo 未知 D0/D1、两段各 24 小时；36 个查询、三个留出培养实验 | 初始开环 0.12774；先前强直达 0.10962；本轮开环 0.10633；同预算直达 0.10625；同配置直达 0.10572；最高概率阶段命中 31/36 | [main/REPORT.md](2026-12-02-latent-time10/main/REPORT.md) |
| 训练截止日之后的 WOT（RNA RMSE ↓） | Dox、2i、serum 等权；C2 终点严格晚于 C1 截止日；查询 18、24、24 个 | 世界模型 0.16662；直达岭 0.17476；沿用起点 0.17504；逐条件 Dox 0.20852 对 0.20558、2i 0.12576 对 0.14029、serum 0.16557 对 0.17840 | [external/REPORT.md](2026-12-02-latent-time10/external/REPORT.md) |
| 人类血液昼夜节律（受试者等权 RNA RMSE ↓） | V1 同芯片 22 人、总时距 7.783–8.300 小时；V3 RNA-seq 11 人、间隔 4 小时 | V1 0.08085/0.06469，直达岭 0.09712/0.07233，沿用起点 0.09305/0.08030；V3 0.08170/0.08228，直达岭 0.13522/0.07470，沿用起点 0.06003/0.07386 | [circadian/REPORT.md](2026-12-02-latent-time10/circadian/REPORT.md) |
| scTIE 多模态与进度（群体均值 RNA RMSE ↓） | 7 个制备各 1,024 核、256 基因；两个独立 D6 只评分；D4→D6 单步与 D2→D6 两步 | 训练 D4 均值 0.27386；起点 RNA 加区域 ATAC 0.57509/0.61541，样本内错配 0.60174/0.65434；RNA 加潜在进度 0.59688/0.64753；D2→D4 变化与两个 D4→D6 实测变化的方向余弦 −0.232、−0.218 | [modal-clock-server/REPORT.md](2026-12-02-modal-clock-server/REPORT.md) |
| DynaVelo 式配对试跑（遮蔽 64 基因群体均值 RMSE ↓） | scTIE；D2-3→D4-2、D4-2→D6、D2-3→D6 两步；三种子 | 真配对 0.0903/0.3106/0.5636；RNA-only 0.1000/0.2997/0.5833；同模型错配 motif 两步 0.5523；固定潜起点 0.2601；固定时钟 0.2247 | [dynavelo-pilot/REPORT.md](2026-12-03-dynavelo-pilot/REPORT.md) |
| 原生转移上的位移监督（标准化单位 ↓） | Jerber 七位留出供体，等预算 80 次更新；D11→D30→D52 | 位移监督方向余弦 0.4561→0.6213，两步终点 0.98124；加路径一致性 0.97280；直接岭 0.23825；阶段均值 0.23148；共同偏移校准 0.97757→0.23422；扣共同变化后 R² 0.0065 | [native/REPORT.md](2026-12-03-dynavelo-pilot/native/REPORT.md) |
| 真实群体配对（Cuomo D2 群体均值 RMSE ↓） | 18 个留出群体、三实验 × 三种子；100 次全批更新 | 阶段边际 0.31818；加 15 组配对 0.31309；加全部 59 组 0.28739；训练 D2 均值 0.23499；直接岭 0.24092；能量距离 0.20685、0.20180、0.19042 | [neural/REPORT.md](2026-12-02-joint-dynamics/neural/REPORT.md) |
| 联合向量场对独立场与直达（留出 RMSE ↓） | Cuomo D3、Jerber D52；匹配遮罩；十轮逐次扩展 | 联合 0.31387/0.14216；独立 0.30667/0.13898；直接岭 0.26762/0.12806，直接核岭 0.10190；实测 D2 重启 0.24902/0.10786；十轮后 0.30225/0.13709 对 0.30230/0.13386 | [field/REPORT.md](2026-12-02-joint-dynamics/field/REPORT.md) · [sequential/REPORT.md](2026-12-02-joint-dynamics/field/sequential/REPORT.md) |
| 同细胞 RNA→ADT 与静态轴迁移（RMSE ↓） | BMMC 四站点、2,400 训练与 1,200 测试细胞；146 个静态肝细胞、1,888 个静态肺细胞；共同基因 14 个（肝）或 16 个（肺） | 全配对 32 维 0.70674；锚点加额外 ADT 0.72051；直接岭 0.73794；肝校准 0.221966 对完整 14 维 0.216862；肺 0.228543 对同预算 Cuomo 0.221921；随机八维轴 61 组、78 组不劣 | [state/REPORT.md](2026-12-02-joint-dynamics/state/REPORT.md) · [pairing/REPORT.md](2026-12-02-joint-dynamics/pairing/REPORT.md) |
| 共享群体流两步分布误差 ↓ | Cuomo 18 条轨迹、3 培养组，Jerber 25 条、2 培养组；每来源 120 次更新 | 状态起流、条件高斯、直达：Cuomo 0.62964、0.58215、0.57462；Jerber 0.56238、0.47513、0.49288；三模块联合 Cuomo 给定实测起始阶段 0.60309、由起点 RNA 推断阶段 0.60671，无阶段流 0.60694、直达 0.60766，相对无阶段流的额外增益 0.00023 | [flow/REPORT.md](2026-12-06-shared-population-flow/flow/REPORT.md) · [REPORT.md](2026-12-06-shared-population-flow/REPORT.md) |
| 阶段模型与表达投影审计（两步开环 RMSE ↓） | Cuomo 36 个两步路径、3 个培养组；核糖体蛋白基因投影 | R32 分阶段保留 0.13693，错换阶段证据 0.18007，同输入直接核岭 0.13264；实测中态重启 0.02297/0.02398，预测中态续推 0.05181/0.03551，起点直达岭 0.04787/0.03598 | [phase/REPORT.md](2026-12-06-shared-population-flow/phase/REPORT.md) · [audit/REPORT.md](2026-12-06-shared-population-flow/audit/REPORT.md) |

## 对照、负结果与更正

1. **时间输入没有让生产转移变好。** 原说法：把已知起始历时接入生产 Transformer 即可提升未来预测。依据：同一预训练、同一 120 步预算下，Jerber D30 由 1.11060 变为 1.11114（7/7 个供体略差），D52 由 1.05841 变为 1.05814（5/7 个供体略好），而同信息直接岭为 0.25647（[neural-clock/REPORT.md](2026-12-02-time-core/bottleneck/neural-clock/REPORT.md)）。当前说法：只保留可选协议与起始时钟输入；该对照中阶段与时长一一对应，未建立独立于培养日程的年龄效应。

2. **潜时间不能完全替代采样日定位。** 原说法：单快照的 Beta 潜时间可承担起点定位。依据：Cuomo Beta 未来误差 0.27684 差于最近训练阶段 0.26992，Jerber 为 0.11804 对 0.11805；WOT 三个完整日程上 Beta 定位 MAE 为 0.471、0.284、0.504 天，最近阶段为 0.031、0.071、0.310 天（[time-model/REPORT.md](2026-12-02-time-model/REPORT.md) · [missing/REPORT.md](2026-12-02-time-core/missing/REPORT.md)）。当前说法：潜时间作为定位弱证据保留，无法替代已知采样日；实际时长仍须由调用方给出。

3. **“分两步复用转移”本身没有独立优势。** 原说法：显式两步开环比同信息直接预测 48 小时更有价值。依据：本轮开环 0.10633 优于旧强直达 0.10962，但同预算直达 0.10625、同配置直达 0.10572；相对同配置两步，留出宏 RMSE 反而升高 0.00062，算子的开发改善 0.00049 未在留出复现（[main/REPORT.md](2026-12-02-latent-time10/main/REPORT.md) · [COMPOSITION.md](2026-12-02-latent-time10/COMPOSITION.md)）。当前说法：收益定位在起点阶段后验与完整起点残差的保留；“两步优于直达”需在更多独立起始群体的真实 24 小时或 48 小时配对上重置检验。

4. **真实群体配对仍不足以替代简单基线。** 原说法：加入真实跨阶段群体对应即可超过训练阶段均值与直接岭。依据：全部 59 组配对把神经递推从 0.31818 降到 0.28739，但训练 D2 均值 0.23499、直接岭 0.24092 仍更低；15 组配对在 expt_44 反向（[neural/REPORT.md](2026-12-02-joint-dynamics/neural/REPORT.md)）。当前说法：配对关系含可测信息，可作为状态设计证据；当前预算下不足以替代直接预测。

5. **联合双块向量场没有稳定跨块收益。** 原说法：两个 RNA 子空间联合积分能利用跨块信息改善多步预测。依据：同为 251 参数时耦合使 Cuomo 综合误差 0.10302→0.10833、Jerber 0.12357→0.10610；冻结配置 0.31387 与 0.14216 落后于同配置独立场 0.30667、0.13898；十轮逐次扩展后为 0.30225、0.13709 对 0.30230、0.13386，两域最远端点仍由直接基线领先（[ode/REPORT.md](2026-12-02-time-core/ode/REPORT.md) · [field/REPORT.md](2026-12-02-joint-dynamics/field/REPORT.md) · [sequential/REPORT.md](2026-12-02-joint-dynamics/field/sequential/REPORT.md)）。当前说法：联合 ODE 只作条件性研究候选，不替换通用转移主干。

6. **第二模态不应设为部署必需。** 原说法：同细胞 ATAC 或 motif 能稳定改善群体未来预测。依据：scTIE 起点 RNA 加实测区域 ATAC 的 0.57509、0.61541 优于错配 0.60174、0.65434，但同任务训练 D4 均值仅 0.27386；探索性转移中真 ATAC 两步改善 0.00064，而错配 ATAC 改善 0.00086；DynaVelo 式配对模型的两步终点上真配对各 0/3 种子胜出错配（[modal-clock-server/REPORT.md](2026-12-02-modal-clock-server/REPORT.md) · [paired/REPORT.md](2026-12-03-dynavelo-pilot/paired/REPORT.md)）。当前说法：RNA 为默认部署输入，ATAC/motif 保留为可消融的训练模态。

7. **进度不能换算成时长，也不能替代完整起点。** 原说法：给出进度差即可推时长，或单个进度标量可替代起点 RNA。依据：scTIE 仅用 D2、D4 定标时留出 D4 平均进度为 0.611，两个未见的 D6 反而为 0.555、0.557；同起止阶段下进度 RMSE 在 Cuomo 为 0.46539、Jerber 为 0.14013，均高于完整 RNA 的 0.29824、0.10592；WOT 上进度只在 Cuomo 三个实验里帮助 2 个、在 Jerber 七位供体里帮助 3 位（[modal-clock-server/REPORT.md](2026-12-02-modal-clock-server/REPORT.md) · [time_probe/REPORT.md](2026-12-02-joint-dynamics/field/time_probe/REPORT.md)）。当前说法：进度只用于阶段定位与弱监督，时长必须外部给定。

8. **共享生成流未在两个来源同时超过直达。** 原说法：学习共享群体流即可在留出来源上优于同输入直接预测。依据：Cuomo 状态起流、条件高斯、直达为 0.62964、0.58215、0.57462；Jerber 为 0.56238、0.47513、0.49288；三模块联合中 Cuomo 共享流 0.60309 对直达 0.60766，相对无阶段模型额外增益仅 0.00023，阶段模型 0.13693 也略逊直接核岭 0.13264（[flow/REPORT.md](2026-12-06-shared-population-flow/flow/REPORT.md) · [phase/REPORT.md](2026-12-06-shared-population-flow/phase/REPORT.md)）。当前说法：只在 Jerber 与 Cuomo 的单项对照出现局部阳性，保留研究原型，不作跨来源性能主张。

9. **无方向或弱方向证据时定向失败（阴性结果）。** 原说法：只要有静态 RNA 就能给出一维进度方向。依据：HSPC 上任意轴方向排序率为 0%，仅以训练根群体定向后为 100%，同样做法在 WOT 2i 只有 44.9%；胰腺 E15.5 单日剪接方向检验中，无方向坐标排序率 14.1%、根群体方案 85.9%、剪接方向 73.3%、反转方向 26.7%，Pre-endocrine→Beta 为 95.0% 但 Alpha 为 50.8%、Epsilon 为 32.3%；WOT 2i 参考直接用于 serum 时误差 0.25858 对 serum 本条件 0.12576，反向 0.24966 对 0.08459（[time-adapter/REPORT.md](2026-12-02-time-adapter/REPORT.md)）。当前说法：方向证据必须有可说明的来源并单独消融，跨协议参考不能直接搬运。

10. **匿名 RNA 的收益不稳健（阴性结果）。** 原说法：额外无标签快照总能改善时间监督。依据：16 组保持基因边缘分布、独立乱序的对照中，Cuomo 正确匿名数据 0.31782 优于乱序均值 0.32298，但 Jerber 正确数据 0.16140 差于乱序均值 0.15632；WOT Dox 上“只用两端日期”0.28304 也优于“加匿名 RNA”0.29908（[time-adapter/REPORT.md](2026-12-02-time-adapter/REPORT.md) · [followup.json](2026-12-02-time-adapter/followup.json)）。当前说法：无标签数据只在部分面板可用更好的边缘分布估计解释收益；不能要求所有静态样本直接参与动力学训练。

11. **数字冲突：同一 Beta 时间头在两包中的数值不一致。** 原说法：time-model 冻结包与 time-core/missing 独立复算给出同一 Beta 头同一分数。依据：time-model 记 Cuomo Beta 未来 0.27684、采样日 MAE 0.205 天，Jerber Beta 未来 0.11804、MAE 1.546 天（[time-model/REPORT.md](2026-12-02-time-model/REPORT.md)）；time-core/missing 记 Cuomo 0.27683、0.256 天，Jerber 0.11792、1.531 天（[missing/REPORT.md](2026-12-02-time-core/missing/REPORT.md)）。两处均保留，不作四舍五入选边；疑因独立重实现与查询集合不同，需以原始回执判定。当前表格中涉 Beta 的行以 time-model 冻结值为准，missing 的复算值单列。

12. **数字冲突/转写疑点：肝细胞校准两步误差。** 原说法：joint-dynamics 主报告称肝细胞与同数 Cuomo 细胞比较的两步误差为 “0.22197 和 0.22810”（[joint-dynamics/REPORT.md](2026-12-02-joint-dynamics/REPORT.md)）。依据：pairing 子报告记校准开环 0.221966、校准实测重启 0.227985，而 0.22810 与同域 Cuomo 校准开环 0.228100 相同（[pairing/REPORT.md](2026-12-02-joint-dynamics/pairing/REPORT.md)）。当前说法：表中采用 pairing 子报告的 0.221966 与完整 14 维 0.216862；主报告原文保留作转写疑点，待原始回执核对。

13. **更正：保留起点残差并非总有益。** 原说法：把完整起点相对参考的偏差带入未来总能改善预测。依据：WOT Dox 去掉起点偏差后由 0.20852 变为 0.18122（反而更好），2i 与 serum 去掉后分别由 0.12576、0.16557 升至 0.17327、0.20784（[external/REPORT.md](2026-12-02-latent-time10/external/REPORT.md)）；WOT 三个完整日程与三个缺窗条件下，单用训练参考均值也略好于额外带入起点残差（[time-model/REPORT.md](2026-12-02-time-model/REPORT.md)）。当前说法：起点残差收益依赖协议与跨度，应按面板报告，不能写成通用规则。

14. **口径疑点：同一 Jerber 物理时钟的两个端点分数。** time-core/clock 子报告正文写“Jerber 最远两步分别为 0.15963、0.16124”，而 comparators 子报告的分跨度结果为一步 0.14615、两步 0.15963，两数与宏平均 0.15289 一致；0.16124 未出现在对照表，与 0.15289 的宏平均也不自洽（[clock/REPORT.md](2026-12-02-time-core/clock/REPORT.md) · [comparators/REPORT.md](2026-12-02-time-core/clock/comparators/REPORT.md)）。本稿只用 0.14615 与 0.15963；0.16124 的归属待原始回执确认，两处原文均保留。

## 限制与未决

- **独立单位与开发暴露。** Cuomo、Jerber 的留出面板此前已用于项目其他研究；WOT 三条件、scTIE 两个 D6、BMMC 四站点共享同一研究或供体，细胞数不能当作独立重复。多数比较是固定面板上的回顾性选型，只有 WOT C2、V3 与部分 time-core 终测在新冻结后生成。
- **没有逐细胞或逐群体的真实生物年龄。** 发育数据没有真实经过小时数真值，潜时间/进度只在采样日或阶段标签上评分；血液队列有独立褪黑素相位参考，但其 24 小时周期结构不能移植到发育潜时间。跨组织、跨处理的通用时钟尚未建立。
- **动作与干预缺失。** 全部证据来自自然分化或同药持续暴露；不同第二次动作、给药顺序、撤药后状态都没有同起点实测终点。共享流、中态重启与联合 ODE 的结论只覆盖自然分化的群体平均端点。
- **静态表示迁移的判据未通过。** 肝、肺 Census 静态主轴在固定读出上未显示特异的动力学增益：肺轴开环 0.228543 差于同预算 Cuomo 轴 0.221921，随机八维轴中 61 组开环、78 组重启不劣于肺轴。可把“能训练观测表示”与“该表示改善真实未来”保留为两个独立判据。
- **模态与数据的局部性。** scTIE 的 motif 为窄区域聚合读数、未做 chromVAR 背景校正；DynaVelo 式试跑未重训作者完整模型；胰腺检验只做简化剪接残差方向，未重训 DynaVelo 或 scVelo。上述结果不能外推为这些方法的上限。
- **复算与预算口径不一。** 各包基因面板、归一化、模型族与训练预算不同；部分对照（逐步融合、WOT 外部 V1 增强直达、十轮扩展）在查看主结果后登记，属探索性证据。跨表数值不可互换，生产骨干也未做同预算整模型重训比较。
- **数字与转写疑点未清零。** 见“对照、负结果与更正”第 11、12、14 条：Beta 头跨包数值差、肝细胞 0.22810 的转写归属与 0.16124 的端点归属，需回到原始回执判定，本稿不对可疑处取边。

## 事实覆盖表

| 关键事实 | 本报告位置 | 原始依据（相对路径） |
|---|---|---|
| 同日程交换起点使 Cuomo 冻结转移由 0.26992 升至 0.33197 | 关键结论表第 1 行 | `2026-12-02-time-model/REPORT.md` |
| WOT 缺窗连续定位相对最近阶段改善 15.6%、12.1%、10.1% | 关键结论表第 3 行、对照第 2 条 | `2026-12-02-time-core/missing/REPORT.md` |
| 生产时间头 D30 1.11060→1.11114、D52 1.05841→1.05814 | 关键结论表第 7 行、对照第 1 条 | `2026-12-02-time-core/bottleneck/neural-clock/REPORT.md` |
| Neural ODE R9 为 0.12552/0.09746，直接岭为 0.11610/0.10776 | 关键结论表第 8 行、对照第 5 条 | `2026-12-02-time-core/ode/REPORT.md` |
| 两步开环 0.10633 对同配置直达 0.10572 | 关键结论表第 9 行、对照第 3 条 | `2026-12-02-latent-time10/main/REPORT.md` |
| 真 ATAC 两步改善 0.00064、错配改善 0.00086 | 关键结论表第 12 行、对照第 6 条 | `2026-12-02-modal-clock-server/REPORT.md` |
| 全部 59 组配对把神经递推 0.31818 降到 0.28739，阶段均值 0.23499 | 关键结论表第 15 行、对照第 4 条 | `2026-12-02-joint-dynamics/neural/REPORT.md` |
| 共享流条件高斯 0.58215/0.47513，直达 0.57462/0.49288 | 关键结论表第 18 行、对照第 8 条 | `2026-12-06-shared-population-flow/flow/REPORT.md` |

## 复核入口

以下链接均相对本主题目录；每个实验包给出报告、协议、主要证据与复算脚本。

**时间表示与未知起点**
- [time-model/REPORT.md](2026-12-02-time-model/REPORT.md) · [time-model/PROTOCOL.md](2026-12-02-time-model/PROTOCOL.md) · [test.json](2026-12-02-time-model/test.json) · [weak_time.json](2026-12-02-time-model/weak_time.json) · [origin_control.json](2026-12-02-time-model/origin_control.json) · [verify.py](2026-12-02-time-model/verify.py)
- [time-adapter/REPORT.md](2026-12-02-time-adapter/REPORT.md) · [time-adapter/PROTOCOL.md](2026-12-02-time-adapter/PROTOCOL.md) · [challenges.json](2026-12-02-time-adapter/challenges.json) · [followup.json](2026-12-02-time-adapter/followup.json) · [elapsed.json](2026-12-02-time-adapter/elapsed.json) · [pancreas.json](2026-12-02-time-adapter/pancreas.json) · [verify.py](2026-12-02-time-adapter/verify.py)
- [missing/REPORT.md](2026-12-02-time-core/missing/REPORT.md) · [missing/PROTOCOL.md](2026-12-02-time-core/missing/PROTOCOL.md) · [missing/test.json](2026-12-02-time-core/missing/test.json) · [missing/verification.json](2026-12-02-time-core/missing/verification.json) · [missing/verify.py](2026-12-02-time-core/missing/verify.py)
- [main/REPORT.md](2026-12-02-latent-time10/main/REPORT.md) · [main/PROTOCOL.md](2026-12-02-latent-time10/main/PROTOCOL.md) · [main/scores.json](2026-12-02-latent-time10/main/scores.json) · [main/frozen.json](2026-12-02-latent-time10/main/frozen.json) · [main/phase-controls.json](2026-12-02-latent-time10/main/phase-controls.json) · [COMPOSITION.md](2026-12-02-latent-time10/COMPOSITION.md) · [composition.json](2026-12-02-latent-time10/composition.json)

**实际时长与连续动力学**
- [time-core/clock/REPORT.md](2026-12-02-time-core/clock/REPORT.md) · [clock/PROTOCOL.md](2026-12-02-time-core/clock/PROTOCOL.md) · [clock/test.json](2026-12-02-time-core/clock/test.json) · [clock/verify.py](2026-12-02-time-core/clock/verify.py)
- [comparators/REPORT.md](2026-12-02-time-core/clock/comparators/REPORT.md) · [comparators/PROTOCOL.md](2026-12-02-time-core/clock/comparators/PROTOCOL.md) · [results.json](2026-12-02-time-core/clock/comparators/results.json) · [within-experiment-training.json](2026-12-02-time-core/clock/comparators/within-experiment-training.json) · [verify.py](2026-12-02-time-core/clock/comparators/verify.py)
- [time-core/ode/REPORT.md](2026-12-02-time-core/ode/REPORT.md) · [ode/PROTOCOL.md](2026-12-02-time-core/ode/PROTOCOL.md) · [ode/frozen.json](2026-12-02-time-core/ode/frozen.json) · [ode/held.json](2026-12-02-time-core/ode/held.json) · [ode/verification.json](2026-12-02-time-core/ode/verification.json) · [ode/verify.py](2026-12-02-time-core/ode/verify.py)
- [bottleneck/REPORT.md](2026-12-02-time-core/bottleneck/REPORT.md) · [bottleneck/checks.json](2026-12-02-time-core/bottleneck/checks.json) · [bottleneck/development.json](2026-12-02-time-core/bottleneck/development.json) · [probe.py](2026-12-02-time-core/bottleneck/probe.py)
- [neural-clock/REPORT.md](2026-12-02-time-core/bottleneck/neural-clock/REPORT.md) · [neural-clock/PROTOCOL.md](2026-12-02-time-core/bottleneck/neural-clock/PROTOCOL.md) · [neural-clock/scores.json](2026-12-02-time-core/bottleneck/neural-clock/scores.json) · [neural-clock/run.py](2026-12-02-time-core/bottleneck/neural-clock/run.py)
- [missing/production/REPORT.md](2026-12-02-time-core/missing/production/REPORT.md) · [production/results.json](2026-12-02-time-core/missing/production/results.json) · [production/check.py](2026-12-02-time-core/missing/production/check.py)

**潜时间与外部时间序列**
- [external/REPORT.md](2026-12-02-latent-time10/external/REPORT.md) · [external/PROTOCOL.md](2026-12-02-latent-time10/external/PROTOCOL.md) · [external/scores.json](2026-12-02-latent-time10/external/scores.json) · [flow-identity.json](2026-12-02-latent-time10/external/flow-identity.json) · [external/verification.json](2026-12-02-latent-time10/external/verification.json)
- [circadian/REPORT.md](2026-12-02-latent-time10/circadian/REPORT.md) · [circadian/PROTOCOL.md](2026-12-02-latent-time10/circadian/PROTOCOL.md) · [circadian/CONFIRMATION.md](2026-12-02-latent-time10/circadian/CONFIRMATION.md) · [circadian/scores.json](2026-12-02-latent-time10/circadian/scores.json) · [strong-scores.json](2026-12-02-latent-time10/circadian/strong-scores.json) · [confirmation-verification.json](2026-12-02-latent-time10/circadian/confirmation-verification.json)

**多模态进度来源**
- [modal-clock-server/REPORT.md](2026-12-02-modal-clock-server/REPORT.md) · [modal-clock-server/PROTOCOL.md](2026-12-02-modal-clock-server/PROTOCOL.md) · [scores.json](2026-12-02-modal-clock-server/scores.json) · [bounded.json](2026-12-02-modal-clock-server/bounded.json) · [isolation.json](2026-12-02-modal-clock-server/isolation.json) · [verify.py](2026-12-02-modal-clock-server/verify.py)

**DynaVelo 式起点与进度**
- [dynavelo-pilot/REPORT.md](2026-12-03-dynavelo-pilot/REPORT.md) · [paired/REPORT.md](2026-12-03-dynavelo-pilot/paired/REPORT.md) · [paired/PROTOCOL.md](2026-12-03-dynavelo-pilot/paired/PROTOCOL.md) · [paired/scores.json](2026-12-03-dynavelo-pilot/paired/scores.json) · [paired/root-control.json](2026-12-03-dynavelo-pilot/paired/root-control.json) · [paired/time-control.json](2026-12-03-dynavelo-pilot/paired/time-control.json) · [paired/verification.json](2026-12-03-dynavelo-pilot/paired/verification.json)
- [native/REPORT.md](2026-12-03-dynavelo-pilot/native/REPORT.md) · [native/PROTOCOL.md](2026-12-03-dynavelo-pilot/native/PROTOCOL.md) · [native/metrics.json](2026-12-03-dynavelo-pilot/native/metrics.json) · [native/calibration.json](2026-12-03-dynavelo-pilot/native/calibration.json) · [native/verification.json](2026-12-03-dynavelo-pilot/native/verification.json)

**群体动力学可学习性**
- [joint-dynamics/REPORT.md](2026-12-02-joint-dynamics/REPORT.md) · [neural/REPORT.md](2026-12-02-joint-dynamics/neural/REPORT.md) · [neural/PROTOCOL.md](2026-12-02-joint-dynamics/neural/PROTOCOL.md) · [neural/verification.json](2026-12-02-joint-dynamics/neural/verification.json) · [neural/verify.py](2026-12-02-joint-dynamics/neural/verify.py)
- [field/REPORT.md](2026-12-02-joint-dynamics/field/REPORT.md) · [field/PROTOCOL.md](2026-12-02-joint-dynamics/field/PROTOCOL.md) · [field/results/scores.json](2026-12-02-joint-dynamics/field/results/scores.json) · [field/results/coupling_scores.json](2026-12-02-joint-dynamics/field/results/coupling_scores.json) · [field/results/development.json](2026-12-02-joint-dynamics/field/results/development.json) · [field/state_probe/REPORT.md](2026-12-02-joint-dynamics/field/state_probe/REPORT.md) · [field/time_probe/REPORT.md](2026-12-02-joint-dynamics/field/time_probe/REPORT.md)
- [sequential/REPORT.md](2026-12-02-joint-dynamics/field/sequential/REPORT.md) · [sequential/PROTOCOL.md](2026-12-02-joint-dynamics/field/sequential/PROTOCOL.md) · [sequential/scores.json](2026-12-02-joint-dynamics/field/sequential/scores.json)
- [state/REPORT.md](2026-12-02-joint-dynamics/state/REPORT.md) · [state/PROTOCOL.md](2026-12-02-joint-dynamics/state/PROTOCOL.md) · [state/results.json](2026-12-02-joint-dynamics/state/results.json) · [state/anchor_control/REPORT.md](2026-12-02-joint-dynamics/state/anchor_control/REPORT.md) · [anchor_control/results.json](2026-12-02-joint-dynamics/state/anchor_control/results.json)
- [pairing/REPORT.md](2026-12-02-joint-dynamics/pairing/REPORT.md) · [pairing/PROTOCOL.md](2026-12-02-joint-dynamics/pairing/PROTOCOL.md) · [pairing/results.json](2026-12-02-joint-dynamics/pairing/results.json) · [lung-results.json](2026-12-02-joint-dynamics/pairing/lung-results.json) · [pairing/verify.py](2026-12-02-joint-dynamics/pairing/verify.py)
- [decision/REPORT.md](2026-12-02-joint-dynamics/decision/REPORT.md) · [decision/PROTOCOL.md](2026-12-02-joint-dynamics/decision/PROTOCOL.md) · [decision/results.json](2026-12-02-joint-dynamics/decision/results.json) · [joint-dynamics/verification.json](2026-12-02-joint-dynamics/verification.json)

**共享群体流**
- [shared-population-flow/REPORT.md](2026-12-06-shared-population-flow/REPORT.md) · [flow/REPORT.md](2026-12-06-shared-population-flow/flow/REPORT.md) · [flow/ROUNDS.md](2026-12-06-shared-population-flow/flow/ROUNDS.md) · [flow/verification.json](2026-12-06-shared-population-flow/flow/verification.json) · [flow/verify.py](2026-12-06-shared-population-flow/flow/verify.py)
- [phase/REPORT.md](2026-12-06-shared-population-flow/phase/REPORT.md) · [phase/PROTOCOL.md](2026-12-06-shared-population-flow/phase/PROTOCOL.md) · [phase/results.json](2026-12-06-shared-population-flow/phase/results.json) · [phase/verify.py](2026-12-06-shared-population-flow/phase/verify.py)
- [audit/REPORT.md](2026-12-06-shared-population-flow/audit/REPORT.md) · [audit/PROTOCOL.md](2026-12-06-shared-population-flow/audit/PROTOCOL.md) · [audit/summary.json](2026-12-06-shared-population-flow/audit/summary.json) · [audit/rows.csv](2026-12-06-shared-population-flow/audit/rows.csv) · [joint.py](2026-12-06-shared-population-flow/joint.py) · [joint_results.json](2026-12-06-shared-population-flow/joint_results.json)
