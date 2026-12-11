# 三位人源供体、六种培养前史及两种再刺激安排

SUM-seq 图 4 提供了一个可整供体留出的检验。每位健康供体各自分离的 naïve CD4⁺ T 细胞在六种条件下极化。作者在第 3 天将各条件的培养物实际拆入两只新孔，继续相同培养至第 5 天。再次换液后，一孔接受 PMA/ionomycin，一孔不再刺激。图 4a 将两种处理都标在第 5 天，唯一的收样标记位于第 5 天加 4 小时。图表把两臂简称为 5d、5d4h。这里有同一极化母培养的姐妹孔和来自不同人的三个起点，缺少拆孔时、再刺激前或第 0 天的实测 RNA。[原论文图 4a 与 Methods](https://doi.org/10.1038/s41592-025-02700-8) · [图 4 原图](https://pmc-oa-opendata.s3.amazonaws.com/PMC12165849.1/41592_2025_2700_Fig4_HTML.jpg) · [原始研究登记](https://ega-archive.org/datasets/EGAD50000001204)

每位供体覆盖 Th0、iTreg、Th1、Th2、Th17、IFN-β 六个前史，随后留空或再刺激。因而有 18 个供体内共同前史、36 份终末样本。作者报告 RNA 与 ATAC 均通过质控的细胞核共 48,153 个。每个供体、前史、后缀只有一个孔。RNA 取样破坏细胞，跨臂可比较同一来源的群体分布，不能把不同核配成同一细胞。三位供体决定独立外推的样本量。实验只有一个末段时距，同孔拆分或增加核数无法识别个体反事实、极化到切点的真实轨迹或再刺激后的下一个时段。[论文图 4 及结果](https://pmc.ncbi.nlm.nih.gov/articles/PMC12165849/)

## 可取得的读出与刻度

EGA 原始 FASTQ 需要数据访问委员会批准。作者的公开分析仓库另给图 4 的逐核数表，可直接用于五个 RNA 程序的群体分布评估。作者代码引用的全基因 Seurat 对象和原始 AUCell 分数文件未出现在固定提交中。两个公开表所含内容如下。[EGA 访问条款](https://ega-archive.org/datasets/EGAD50000001204) · [作者代码及图表](https://archive.git.embl.org/grp-zaugg/sum-seq_analysis.git)

| 表 | 内容与用途 | 固定 Git blob |
|---|---|---|
| Figure4b_UMAP.tsv | 按核列出供体、前史、时间标签和 Condition，另有双模态 UMAP。该表未发布条码列 | 6b9bcf2a4b53d98ab879e9707d7d2b9087ff29fe |
| Figure4c_AUCell_scores.tsv | 长表。每个明确的细胞核 ID 各有 iTreg、Th2、Th1、Th17、IFNB 五个标记集的 RNA 程序秩及两列相同坐标 | 58d14fef68fde88d72c84e8617931c09402f5010 |

每一组基因事先取自独立的 Cano-Gamez 等人研究，图 4 脚本在全部供体和条件的细胞核中，对每个程序的 AUCell 分数取降序秩，并给并列值取平均。故作者的整数、半整数是全队列参照的秩，靠前表示该程序表达较强。本包同时保留原秩与方向翻转后的 0–1 刻度。程序名称是评分轴，极化动作来自样本标签。二者不要互代。留出供体的个体条件标签可在拟合时封存，但已发表的全队列秩包含这些核，无法还原只用训练供体重新建立的参照分布。也无法由五个秩恢复基因表达幅度。[标记集来源](https://doi.org/10.1038/s41467-020-15543-y) · [作者图 4 分析仓库](https://archive.git.embl.org/grp-zaugg/sum-seq_analysis.git)

## 复跑与划分

在授权服务器执行以下命令。首次运行需要联网、Git、NumPy 和 pandas。仓库的 Git pack 约 41 MB。程序锁定提交 dc77553fbee359f61713e5b900c1be50f6733576 和上表的两个 blob，按核 ID 整理五项读出，用条件前缀和作者原样输出的两列坐标验证两表关系。坐标只用于核对身份。[准备脚本](source.py)

~~~sh
python source.py --raw raw/sumseq --out panels/sumseq.npz
~~~

NPZ 中 score、rank 是核数 × 5 的矩阵。program 为列名，cell、donor、history、action 和 time_label 为逐核标识。action=0 表示不再刺激，action=1 表示 PMA/ionomycin。随附 JSON 登记每孔实际覆盖。同一供体的全部核和两个后缀应进入同一折。以实测某个终末臂更新后推另一臂时，任务属于有额外终末观测的姐妹孔预测；若声称预测来自干预前中态，测试时只能给两臂共享的前史信息。两种预算可分别与同输入直接预测、训练供体同前史的分布模板比较。[固定实验设计](PROTOCOL.md)

既有项目多次使用 LARRY 的持续条件轨迹和 WM989 的一条母培养。此次查阅研究索引和既有报告，未发现上述 SUM-seq T 细胞数据的评测记录。另一候选 GSE178429 有多位供体和 1、6 小时的处理，GEO 原始方法明确 Golgi 抑制剂自开始便与刺激共同加入，因此其 6 小时条件没有已观测的中途换药。[LARRY 历史结果](../../midpoint-state/2026-12-02-response-memory/REPORT.md) · [WM989 历史登记](../2026-12-11-replicated-transition/PROTOCOL.md) · [GSE178429 原样本处理字段](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5390993)
