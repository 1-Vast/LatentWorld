# 人 iPSC 内胚层分化的实物建库板重复

Cuomo 等将 4–6 个供体细胞系混合培养，在诱导前及其后每 24 小时收样。细胞分选进入有唯一编号的 384 孔板，各孔作 Smart-seq2 逆转录和独立文库，每块板对应一条测序 lane。此处同一供体、培养和日期的两块板分别估计群体表达，板间差异混合了细胞抽样、分选、建库和测序差异。该设计不能单独估计培养间变异。[论文方法](https://doi.org/10.1038/s41467-020-14457-z)

原始来源为作者 Zenodo v1 的已 QC 细胞表与 Salmon 估计表达计数压缩包。核对了两个文件的官方 MD5，复用项目已有副本。表达文件允许非整数。按细胞 ID 连接样本表，对每个细胞系、培养、时间和实物板分别加总 11,231 个基因的估计计数，然后在这些已公布基因内按列计算自然对数 log1p(CPM)。同一阶段的两份板表达等权。固定基因全集已经过原作者跨实验的表达过滤。原始公开许可为 CC BY 4.0。[官方数据与校验值](https://zenodo.org/records/3625024)

| 文件 | 轨迹 | 培养 | 供体 | 时间 | 覆盖 |
|---|---:|---:|---:|---|---|
| cuomo-plates.npz | 70 | 12 | 67 | 0、24、48 h | 24 h 每条双板，两个端点有实测表达。只允许一个 48 h 窗口起点 |
| cuomo-all-plates.npz | 160 | 28 | 125 | 0、24、48、72 h | 188 个含三个实测阶段的 48 h 窗口，两种起点各 94 个，88 条轨迹支持两种起点 |

全时点面板使用全部 36,044 个细胞，放入 817 个细胞系×板条目和 142 张物理板。固定三时点面板使用其中 19,033 个细胞。两者的公共轨迹在前三时点的 x、rep、板 ID 和细胞数逐值相等。用原始文件独立重算首个基因在三时点面板所有 396 个供体×板上的表达，最大绝对差 2.38×10⁻⁷。

`x[n,t,g]` 是板等权平均，`rep[n,t,k,g]` 是单板表达。缺板处为 NaN、`plate_ids` 为空字符串、`cells_per_plate` 为零。缺少整个时点时，`x` 整行也为 NaN。板序号只在同一培养和时点内有意义。每条轨迹标签含培养和细胞系。独立划分所需的供体与培养分别保存在 `donor_ids` 和 `culture_ids`。保守的 `groups` 把所选培养按观测到的相同供体连成分量，在严格三时点面板有 9 组，在全部时点面板有 5 组。全时点面板有 24 场培养经共享供体间接相连，部分桥接培养无可评估的三时点窗口。

## 对照上一轮

逐行核对上轮归档的四个角色字段，80 行中训练 33、开发 18、外测 18、omit 11。与该轮正式评估的 14 个培养实验比较，有 3 个其他培养提供额外完整窗口。下表末列进一步排除上一轮正式 Cuomo 行里出现过的供体。计数限定于上一轮 Horizon10，不能说明项目历次工作对同一研究的暴露。

| 培养 | 完整窗口 | 中态 | 与旧培养及旧供体都不同的窗口 |
|---|---:|---|---:|
| expt_21 | 6，均从 24 h 起 | 单板 | 2 |
| expt_34 | 10，两个起点各 5 | 双板，5 行在上一轮标为 omit | 4 |
| expt_37 | 6，均从 0 h 起 | 双板 | 6 |

只有 expt_37 的全体供体与上一轮 14 个培养的全部已 QC 供体完全不重叠。其余两场培养内同时有重叠和不重叠的供体。上一轮固定的 64 个 Ensembl ID 在新面板均存在。逐行标注见同目录 coverage-by-trajectory.tsv，培养汇总见 coverage-by-culture.tsv，基因在新矩阵的确切位置见 previous-overlap.json。

Strober GSE122380 公开计数有 297 个不同的细胞系×日列，无同一供体日期内的第二个群体样本。Blake 等的 GSE98411 有逐日人内胚层表达及两个重复的人供体，其重复来自分别启动的培养批次，未核实同场内的第二个建库或取样单位。Chu 等在人 ESC 内胚层分化中有 24 h 和 36 h，随后直接采 72 h。这三项均未进入板差异面板。[Strober GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122380) · [Blake 原文](https://doi.org/10.1186/s13059-018-1490-5) · [Chu 原文](https://doi.org/10.1186/s13059-016-1033-x)

## 复现

在项目根目录执行。输出目录中的同名前缀 TSV 列出逐板总量及细胞数，压缩 cell-map 按细胞 ID 记录所属板与板孔，JSON 记录计数来源及摘要。审计可另读取 source 目录中由上一轮面板原样导出的 prior-roles.npz。

```powershell
python research/2026-12-03-reliability10/sources/human/prepare_cuomo.py 'datatset/Cuomo 2020' D:/cell/remote/lcw_reliability10_20261203/human
python research/2026-12-03-reliability10/sources/human/prepare_cuomo.py 'datatset/Cuomo 2020' D:/cell/remote/lcw_reliability10_20261203/human --all-times
python research/2026-12-03-reliability10/sources/human/audit_prior.py . D:/cell/remote/lcw_reliability10_20261203/human research/2026-12-03-reliability10/sources/human
```
