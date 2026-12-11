# C2C12 肌肉与 3T3-L1 成脂时间序列

2026-12-03。肌肉七研究主面板在原五项研究基础上加入 **GSE69451、GSE151218**。两个新增研究在 0、24、48 小时各有两份明确标为生物重复的 RNA 样本。鼠成脂面板来自三个研究，共 21 份 RNA 样本，与人原代脂肪面板分开使用。

数据文件保存在 `D:/cell/remote/lcw_increment10_20261203/cultures`。表中维度依次为研究、时点、该时点的样本槽位、基因。每个 GEO 研究贡献一条群体轨迹。同一细胞系的多个研究有不同实验室和文库来源，不能按研究数量推断供体数量。

| 文件 | `rep` 形状 | 实际样本数 | 研究用途 |
|---|---:|---:|---|
| `muscle_7study_0_24_48_rank.npz` | 7 × 3 × 3 × 13,305 | 57 | 肌肉主面板。原五项、GSE69451、GSE151218。可同时留出这两个新增研究 |
| `muscle_8study_0_24_48_rank.npz` | 8 × 3 × 4 × 13,177 | 69 | 七项加 GSE312993 WT，作为重复层级的敏感性分析 |
| `muscle_6study_0_24_48_rank.npz` | 6 × 3 × 3 × 7,404 | 51 | 原五项加早期芯片 GSE1984。两个新增 GSM 的培养层级未核实，仅探索分析 |
| `mouse_adipose_3study_0_24_48_rank.npz` | 3 × 3 × 3 × 53,399 | 21 | 三个独立鼠 3T3-L1 成脂研究。每个时点每项研究有 2、2、3 份 RNA 样本 |

四份文件均含 `x`、`rep`、`genes`、`groups`、`ids`、`times`、`replicate_ids`。`times=[0,24,48]`。`x` 为同研究、同时间实测 RNA 样本的均值。空重复槽位以 NaN 和空 GSM 标出。同一 `k` 只表示该时点内的槽位，不能连接成同一物理孔的纵向记录。逐项读回校验显示四份文件均与 `nanmean(rep,axis=2)` 完全相等。

## 新增肌肉研究的复孔层级

| 来源 | 0 / 24 / 48 h | 实验条件和证据 |
|---|---:|---|
| GSE69451，Aalborg | 2 / 2 / 2 | 仅取 `Undiff-Day_2 dataset` 的正常培养 C2C12，对应 GSM1702838–43。系列设计把这三组与转染组明确区分，六个样本的原始标题均写明 `biological rep`。对齐基线为分化前生长培养基。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE69451) · [论文](https://pubmed.ncbi.nlm.nih.gov/29618024/) |
| GSE151218，UMass Medical School | 2 / 2 / 2 | 仅取 GM、DM24、DM48 的 DMSO vehicle 组。GEO 总体设计明示每个处理、每个时点均从两个生物重复提取 RNA。基线为生长期并接受相同溶剂预处理，分化后培养基也含溶剂。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE151218) · [论文](https://pubmed.ncbi.nlm.nih.gov/34289068/) |
| GSE312993，Almazov National Medical Research Centre | 4 / 4 / 4 | 仅取未改造的 WT-C2C12。分化后第 1、2 日均有明确的标本、独立 BioSample/SRX 和原始计数列。来源实际编号为 rep1、3、4、5。GEO 记载每个阶段提取总 RNA，没有给出各重复的孔位、独立培养批次或相关论文编号。八研究版保留此项，单列其证据层级。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312993) |
| GSE1984，Sartorelli 数据 | 2 / 2 / 2 | 原始样本描述逐一确认生长培养基、分化培养基 24 h、分化培养基 48 h，仅选 `VSM-con`。每份样本有单独 GSM 与 CEL 文件。公开记录及可核对的论文资料未明确这六份分别来源于独立培养或独立 RNA 提取。六研究版仅用于探索。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE1984) · [研究论文](https://pubmed.ncbi.nlm.nih.gov/15130492/) |

原五项为 GSE11415、GSE16992、GSE20059、GSE224489、GSE294800。同一平台的原始资料来自[上一轮肌肉来源审计](../../../2026-12-03-reliability10/sources/muscle/README.md)。七、八研究样本表保留每列的研究、GSM、原列名、时间与槽位。[七研究样本表](muscle_7study_samples.tsv) · [八研究样本表](muscle_8study_samples.tsv) · [六研究样本表](muscle_6study_samples.tsv)

## 鼠 3T3-L1 成脂来源

| 来源 | 0 / 24 / 48 h | 实验条件和证据 |
|---|---:|---|
| GSE95533，Siersbæk 等 | 2 / 2 / 2 | 正常培养的 3T3-L1，常规成脂诱导。仅选 `RNA_D0/D1/D2_Exp1/2`。论文 STAR Methods 的 mRNA-seq 段明确说明两次生物重复来自不同次分化。原作者另外发布了逐样本的 RefSeq 计数表。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE95533) · [论文](https://doi.org/10.1016/j.molcel.2017.04.010) |
| GSE174132，Suzuki 等 | 2 / 2 / 2 | 常规成脂诱导，基线与 DFO-minus 组。GEO 对应的每份文库均注明 untreated；论文的 RNA-seq 图注明确说明两份生物重复，样本层级另由系列设计的每时点两份 RNA 支持。发布方的 bigWig 合并了重复，面板改用逐 GSM 计数。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174132) · [论文](https://doi.org/10.1093/nar/gkad342) |
| GSE239950，UCLA | 3 / 3 / 3 | 仅选诱导前曾暴露 DMSO 溶剂的 3T3-L1。0 日更换成脂培养基，1、2 日采收。三个时点各有三个有独立编号的 RNA 样本，GEO 和论文支持按处理、时点分别采收。公开说明未给出逐孔条码或注明重复是否来自不同传代批次。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE239950) · [论文](https://doi.org/10.1210/jendso/bvae029) |

三个研究的 21 个 GSM 均由同一个 ARCHS4 mouse 基因计数接口重新定量结果提供。数据采用该服务返回的大写基因符号，两份压缩表的 53,511 行标识及顺序完全一致。删除重名标识的所有行后保留 53,399 个唯一基因。特征集合仅由行标识决定，没有按任何时点的表达量筛选。[样本表](mouse_adipose_samples.tsv) · [ARCHS4 数据与服务](https://archs4.org/help)

## 映射与复现

1. 从同机保留的原五研究 NPZ 开始，或用[上一轮构建脚本](../../../2026-12-03-reliability10/sources/muscle/build_panel.py)重建。GSE69451 用 GPL6246 官方注释的单符号探针，多个探针取中位数。GSE151218 作者逐 GSM 发布的表达表已过滤未表达基因，因此采用 ARCHS4 完整计数，按不区分大小写后仍两侧唯一的鼠基因符号与旧面板对应。GSE312993 的 Ensembl ID 通过原五研究的 GSE224489 同物种注释映射，去除有歧义的 Ensembl ID。GSE1984 使用 GPL81 官方单符号探针注释。
2. 每个面板单独取得固定基因交集，在该交集内重新计算每一份 RNA 样本的平均并列秩，输出 `(rank−0.5)/G`。旧五项保存的秩保持原生值的完整序和并列关系，因此重新在子集排序得到相同的秩。七、八、六研究各自有独立的基因全集。每个面板的模型应在相应尺度上训练和测试。
3. 获得当前快照时，公开的 GEO 矩阵与注释由 HTTPS 下载。ARCHS4 的 SIGPY 端点按明确 GSM 清单实际返回 ZIP，每个 ZIP 仅含 `matrix.tsv`。下面三份清单记录准确的下载地址、文件字节数、本地计算的 SHA-256 及输出校验值。[七/八研究获取清单](muscle_expansion_manifest.json) · [鼠成脂获取清单](mouse_adipose_manifest.json) · [六研究获取清单](muscle_6study_manifest.json)

在项目根目录运行以下 PowerShell 命令。所需 Python 包为 NumPy、SciPy 和 pandas。`$dataDir` 放置获取清单中的新输入文件及下载器生成的同名 `.receipt.json`。`$oldDir` 为原五研究数据及映射目录。

```powershell
$dataDir = 'D:/cell/remote/lcw_increment10_20261203/cultures'
$oldDir = 'D:/cell/remote/lcw_reliability10_20261203/muscle'
$src = 'research/2026-12-03-increment10/sources/cultures'
python "$src/build_muscle_expansion.py" --data $dataDir --previous $oldDir
python "$src/build_mouse_adipose.py" --data $dataDir
python "$src/extend_muscle.py" --data $dataDir --previous $oldDir
```

若需从公开接口重新获取，清单中的 GEO 链接可直接用 dataset-scout `download_file.py --url <source_url> --output <path> --checksum sha256:<sha256> --execute` 恢复每份正式输入。对于 ARCHS4，优先复用已校验的 ZIP。任务链接过期时重新调用 `GET https://maayanlab.cloud/sigpy/data/samples`，参数 `species=mouse`、`gsm_ids` 为逗号分隔的样本表 GSM。用响应的 `task_id` 请求 `/data/samples/status/{task_id}`，状态为 `SUCCESS` 后从 `/data/samples/download/{task_id}` 下载。公开服务没有返回所用 HDF5 构建版本，故用样本清单和下表中解压后的原始 TSV 哈希固定此次输入。

| 压缩文件 | 导出的 GSM | `matrix.tsv` 的 SHA-256 |
|---|---|---|
| `archs4_gse151218_6samples.zip` | GSE151218 的 6 个 DMSO 样本 | `089938b1367dcaa96f16b3cb682473826441af5d703a02948884d8eb47675158` |
| `archs4_gse95533_gse174132_12samples.zip` | GSE95533 与 GSE174132 共 12 份 | `e7471e2eecf9ef0f61b39165090ec89dd123211b81d2b4a22e0e809167df82a2` |
| `archs4_gse239950_9samples.zip` | GSE239950 的 9 个 DMSO 样本 | `e56e6ed93037b825ce6ff71c09d0b09c2d824c703363d545a314f3eb4c4619cd` |
