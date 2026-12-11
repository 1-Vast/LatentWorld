# ERK-KTR 光脉冲序列的历史覆盖与外部验证单位

2026-12-11 核对了作者论文、源仓库、两份 Zenodo 压缩包的中央目录及代表性成员表头。最适合比较**新时间模式**的是 2023 年 MCF10A 数据的 15 份间隔编码实验；最适合比较**新研究、细胞背景及采集日**的是 2025 年 BEAS-2B 的四个日期。后者四日共同使用一条光照序列，所以不提供四个新序列。以下鉴别基于可追溯的项目归档；两研究的作者均已分析和发表这些数据。[2023 数据版本](https://doi.org/10.5281/zenodo.7808385) · [2025 数据版本](https://doi.org/10.5281/zenodo.15282876)

## 2023 年 MCF10A 和 optoFGFR

Zenodo v1.1 的唯一包为 `Nalecz-Jawecki_et_al--Source_Data.zip`，723,609,060 字节，发布 MD5 为 `4aef737b263424dbdb06e15f827ccad2`。实测 HTTP 206 成功仅读取最后 65,536 字节，ZIP 中有 86 项，其中 81 个 CSV。另以字节范围读取了列说明、两种间隔编码代表成员的 CSV 表头。数据授权 CC BY 4.0，作者分析代码授权 BSD-3-Clause。早期 Zenodo 版本漏了一份实验文件，以下成员数均针对 v1.1。[数据文件](https://zenodo.org/records/7808385/files/Nalecz-Jawecki_et_al--Source_Data.zip) · [数据许可登记](https://api.datacite.org/dois/10.5281/zenodo.7808385) · [作者代码](https://github.com/pawelnalecz/pulsatile-information/tree/03f9a059d91caa2b72873e2317134ea7f7500203)

| ZIP 内 `Nalecz-Jawecki_et_al--Source_Data/` 下的成员 | 已核覆盖 | 可检验的独立性 |
|---|---|---|
| `binary_encoding/binary_rep*_pos*_period{3,10,15}.csv` | 每间距五个重复号、每重复两个视野，共 30 份 | 3、10、15 分钟的重复对应 2021-04-27、04-28、04-29、05-01、05-02。多个周期复用这些日期。 |
| `binary_encoding/*period{5,7}.csv` | 每间距四个重复号、每重复两个视野，共 16 份 | 作者内部目录均标为 2021-04-07，对应同日期序列的 part1 / part2。论文中的生物重复定义与采集日期是两个层级，文件名的 rep 不足以证明日期独立。 |
| `binary_encoding/*period{20,30}.csv` | 20 和 30 分钟各十个视野，都只标 rep1 | 作者映射标为 2019-09-03 同一次采集，同编号位置先 30 分钟（内部范围 0–610），后 20 分钟（610–1050）。可检验较宽间距迁移；两协议合计只有一个采集日。 |
| `interval_encoding/min3_mean{20,25,30,35,40,50}.csv` | 六份，分别对应 2021-03-15、2019-10-18、2021-03-18、2019-10-08、2021-03-30、2019-10-03 | 六个日期，一份文件承载一条作者实际采用的变间隔协议。论文描述技术空隙为两分钟；文件名中的 mean 为设计参数，不能由其重建实测脉冲。 |
| `interval_encoding_with_minimal_gap/min{10,15,20,25,30}_optmean_rep*.csv` | 前四个最小空隙各两份，30 分钟一份，共九份 | 日期按作者实验映射见下。该组能检验不同空隙下共享转移能否复用；每档的独立实验仅 1 或 2 份。 |

九份有最小空隙的数据按 rep1 / rep2 排列为 min10 的 2020-01-31 / 2021-04-06，min15 的 2020-02-08 或 09 / 2021-04-26，min20 的 2019-11-14 / 2019-11-09，min25 的 2021-09-09 / 2021-09-10，min30 的 2021-04-21。min15 第一个实验的工作目录标 02-08，目录内采集名标 02-09，只计一个实验。以上日期通过作者内部实验名到正式 CSV 名的函数连接；部分旧 mean 标签在导出时改名，例如旧 `min3_mean20` 正式名为 `min3_mean25`。[原始目录、日期与正式命名映射](https://github.com/pawelnalecz/pulsatile-information/blob/03f9a059d91caa2b72873e2317134ea7f7500203/code/core/experiment_manager.py)

对 min10 和 min20 的四个候选另做了实测灯表核查。每份只读取该 ZIP 成员开头的 262,144 个压缩字节，流式解压完整 CSV 行。各前缀均包括五个 track ID 的部分记录，其并集覆盖 0 至 1619 分钟，逐分钟无缺口，重复出现的同一分钟光标全部相同。表中计数仅对应这段直接核验的时间范围。CRC32 是 Zenodo 中央目录登记的完整成员校验值；读取完整成员的程序应再验证 CRC。

| 正式成员 | 作者内部实验名 | 采集日 | 0–1619 分钟脉冲数 | 开头四个脉冲分钟 | 成员 CRC32 |
|---|---|---|---:|---|---|
| `min10_optmean_rep1.csv` | `min10_optmean` | 2020-01-31 | 85 | 91、102、123、135 | `0dec0e12` |
| `min10_optmean_rep2.csv` | `min10_optmean_new` | 2021-04-06 | 78 | 89、101、115、127 | `48e70160` |
| `min20_optmean_rep1.csv` | `min20_optmean` | 2019-11-14 | 48 | 90、114、165、187 | `99a739eb` |
| `min20_optmean_rep2.csv` | `min20_optmeanb` | 2019-11-09 | 48 | 89、110、137、158 | `7c0fda22` |

以各自第一个实测脉冲为零点，四份的第一个实际间隔分别为 11、12、24、21 分钟。这个差异已足以排除四者对同一完整日程的重放。四个采集日期和四个不同输入串可分别登记；同实验室、同一细胞系及相似的区间生成规则都可能引入相关性。样本数是四个日期，每档空隙各两个日期；四份文件无法单独识别间隔分布改变和培养日期改变的效应。[作者实验表](https://github.com/pawelnalecz/pulsatile-information/blob/03f9a059d91caa2b72873e2317134ea7f7500203/code/core/experiment_manager.py) · [实测灯标所在原始包](https://doi.org/10.5281/zenodo.7808385)

**既有曝光。** 早期项目在 5/10/15 分钟、pos01、rep1–3 拟合，已在 3/5/7/10/15 分钟的 pos01/02、rep4/5 可用组合上评分，共 16 个面板。10 分钟重复还用于四、八、十二槽推演，pos02 的互补序列也已多次评分。仅检查 10 分钟长窗的研究报告会低估历史曝光。在当前可索引项目记录中，未找到 20/30 分钟或两组间隔编码 CSV 参与项目拟合或评分的直接记录。作者论文对二进制使用同一 19 槽固定串及逐位互补串，换间距保持了动作位序列的结构；不同视野并非同一细胞的两种处理。[原多间距协议及登记](../predictive-branches/external/PROTOCOL.md) · [十分钟历史长窗](../2026-12-10-erk-long-rollout/PROTOCOL.md) · [作者论文的三种刺激协议](https://doi.org/10.1371/journal.pcbi.1011155)

**可用读数与筛选。** CSV 一行对应 `track_id,time_in_minutes`；`is_light_pulse` 标出本分钟实际登记的 470 nm、100 ms 光照。原项目主要读数为当帧 `log(nuc_ERKKTR_intensity_mean / img_ERKKTR_intensity_mean)`，只在两量均正时计算。整帧分母涉及该视野其他细胞，但在同一帧可取得。作者另给 120 分钟历史归一化及转位派生值，`is_preselected` 的整轨迹活跃度筛选会用到后续信息。作者资料还描述部分间隔实验中约四小时的休息段、初始饥饿段，并在其信息率任务中排除首脉冲和休息后的第一脉冲。对未来预测应按具体问题预先规定这些段如何评分。若保留，应记录真实经过时长和既往处理史；若排除，须保留排除数。缺测帧和缺失灯记录均不可默认为无变化。[列定义与发布归档](https://zenodo.org/records/7808385) · [作者数据导出与预筛选](https://github.com/pawelnalecz/pulsatile-information/blob/03f9a059d91caa2b72873e2317134ea7f7500203/code/figures/export_data.py) · [论文方法](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011155)

新机可以复用旧项目 `prepare.py` 中 `read_slice`、`member` 和 `panel` 的精确 Range、DEFLATE 与 CRC32 校验。其现有 CLI 写死了十分钟文件名。读取本轮成员时先列中央目录，选取上述完整内部路径；对新间隔逐文件核对每分钟各轨迹的灯位一致性，按文件的实际 `is_light_pulse` 计算间隔、静息段及动作窗口，并保存成员 CRC32 和源内容 SHA-256。选择固定 ID 时披露整段跟踪导出自身的可见性限制。例可先用 `interval_encoding/min3_mean25.csv` 与 `interval_encoding_with_minimal_gap/min10_optmean_rep1.csv` 审计两个设计，全部模型比较应使用预登记的完整来源范围。[可复用的 ZIP 读数与函数](../../midpoint-state/2026-12-02-state-reuse/pulses/prepare.py)

## 同作者 2025 年外部实验

2025 年的 Nałęcz-Jawecki、Roth 等研究使用相同类型的光控受体，在 STE-1 与 BEAS-2B 中测量荧光 ERK-KTR。Zenodo 包 4,531,386,188 字节，发布 MD5 为 `7bc501d2a9d5597c1fcb2e4c155337ac`，CC BY 4.0；需读取 ZIP64 绝对偏移。中央目录列出 225 项，六个实验日期各有独立 `metadata.yaml`。STE-1 两日为 2024-07-30 和 2024-08-08。BEAS-2B 四日见下。当前项目历史中尚未找到该数据 DOI 或两细胞系用于项目评分的记录。采集单位、细胞身份与旧 MCF10A 不同。[原始研究](https://doi.org/10.1038/s41598-025-23075-y) · [数据与许可](https://zenodo.org/records/15282876) · [ZIP 文件](https://zenodo.org/records/15282876/files/Nalecz-Jawecki_et_al--Source_Data.zip)

| BEAS-2B 日期 | 无抑制剂、100 ms 的可用跟踪文件前缀 | 主外推选取 |
|---|---|---|
| 2024-10-22 | `b2b_B2B_1`、`b2b_B2B_2` | repetition 1 |
| 2024-11-27 | `wt_1`、`wt_2` | repetition 1 |
| 2024-12-23 | `b2b_ctrl_1`、`b2b_ctrl_2` | repetition 1 |
| 2025-02-04 | `b2b_ctrl_1`、`b2b_ctrl_2` | repetition 1 |

四份 YAML 和八个无药 16-bit CSV 表头已用局部 HTTP 字节读取核对。无药条目满足 `not well.get("inhibitors")` 且 `exposition=0.1`。跟踪成员由 `wells[].path_tracks` 指定。YAML 的单位是每时间点 60 s，顶层 `pulses` 是已登记的曝光时刻（秒），四日都是同一串 59 次，首个 5,460 s，末个 67,860 s。首五个分钟位为 91、126、145、175、209。每分钟一次成像；这些记录支持分钟级输入，单帧内报告器曝光与 488 nm 光照的先后顺序未从元数据确定。把灯分钟自身的强度当作“给药前测量”会产生时序歧义，切点历史可截至前一帧；四日不能用于四条独立序列的置信推断。[作者对实际日程与重复假设的说明](https://github.com/pawelnalecz/pathway-bitrate#protocol-generation) · [日期、光照和跟踪数据](https://doi.org/10.5281/zenodo.15282876)

CSV 给出 `track_id,time_in_seconds,nuc_ERKKTR_intensity_mean,img_ERKKTR_intensity_mean,img_ERKKTR_background` 等。主面板保留旧项目的正向核/全图对数，同时给出按 2025 作者公式校正背景的同向量及其相反数。四日手工 KTR 背景均为 103；作者切掉低于 0.03 倍背景的校正后核强度，再用全图减背景量与之取比，发表曲线使用其对数。按报告器原信号与背景校正两套计算分别解释。BEAS-2B 的 ERK-KTR-mCherry 也响应 calcineurin，早期核转位可与后期 ERK 相关响应方向相反；同一数学比值不能自行证明跨细胞背景有相同的 ERK 活性尺度。STE-1 使用 ERK-KTR-mRuby2，另需按细胞背景与条件独立审查。作者使用过短轨和受体表达筛选，其中整条轨迹统计不能作为预测时可得的数据来挑选测试细胞。[作者轨迹标准化实现](https://github.com/pawelnalecz/pathway-bitrate/blob/6b2eeb0395ad7ddf87b54f9f78b5706c0ea67084/src/data_preprocessing.py#L25-L58) · [生物读数与处理条件](https://doi.org/10.1038/s41598-025-23075-y)

新机运行 `python -B prepare_beas.py --out OUT`。需 requests、NumPy、pandas 和 PyYAML。脚本保留四份原始 YAML 和四个固定无药重复 1 的成员，记录每份 CRC32、SHA-256、实际日程与测量条件。每个日期独立输出 `YYYY-MM-DD.npz`，含 `time,track,y,light`、两种有符号的背景校正量和秒级脉冲时刻；时间轴以分钟计，行是当份文件中数值 ID 最小的至多 96 条轨迹。程序不按是否响应或最终轨长筛人。只取所需成员，故可验证各成员的 CRC 及内容哈希，整个 ZIP 的 MD5 保留为发布方登记值。[数据准备脚本](prepare_beas.py)

通道时序另外审计。首个无药成员的首几行已核实为 0、60、120 秒等实测帧，并同时提供全图 OptoFGFR 强度。程序在完整所选成员中按帧找出受体通道存在正强度的秒数，与 YAML 逐项比较，分别列出额外成像帧和未见正强度图像的计划脉冲。这一审计可发现相机与日程错位；实际递送光子剂量和同分钟内通道顺序仍需仪器记录确认。[2025 原始数据](https://doi.org/10.5281/zenodo.15282876)

第二个无药井的技术对照运行 `python -B prepare_beas.py --out OUT --replicate 2`。默认 `--replicate 1` 的结果直接在 OUT，第二井单独位于 `OUT/rep2/`；原始成员和日期 YAML 共用 `OUT/raw/`。单独的结果根目录也可传 `--raw-cache /path/to/shared/raw`。比较时先在井内汇总轨迹和合格时窗，再在同一天内等权汇总两个井，最后让四个日期等权；可并列报告井间一致性。两井增加的是同日技术对照，独立采集日期保持四个。
