# 糖皮质激素再次刺激的独立人源 RNA 证据

## 两种前史，在同一 Dex 后缀下测量

Provençal 等与 Bothe 等使用不同实验室、不同细胞和不同平台。Provençal 等在同一株永生化人胎儿海马祖细胞 HPC03A/07 增殖、分化的 10 天内给予 1 µM 地塞米松（Dex）或乙醇，洗脱 20 天，再给予 100 nM Dex 或载体 4 小时。急性实验 GSE119843 有 15 份表达芯片。作者样本表、GEO 处理字段、标题与细胞冻存管标识一致。每支冻存管对应三个培养样本，五支管来自同一细胞系。重复单位可取管，无法当作五名供体。[原论文图 3B](https://pmc.ncbi.nlm.nih.gov/articles/PMC7519233/) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119843) · [作者样本表](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119843/suppl/GSE119843_02_pheno_geo_acute.txt.gz)

| 冻存管 | 载体→载体 | 载体→Dex | Dex→Dex |
|---|---|---|---|
| 9  | GSM3384995 | GSM3384993 | GSM3384994 |
| 10 | GSM3385004 | GSM3385002 | GSM3385001 |
| 11 | GSM3385000 | GSM3384999 | GSM3384998 |
| 12 | GSM3384997 | GSM3384992 | GSM3384996 |
| 13 | GSM3385006 | GSM3385005 | GSM3385003 |

可用每管的 `Dex→Dex − 载体→Dex` 评价相同后续刺激下的前史效应，也可用 `载体→Dex − 载体→载体` 评价初次响应。Dex 前史缺少同时刻的末次载体臂，不能由这三格求出交互双差。12 号管的载体→Dex 样本与另两臂分属不同芯片，其余四支管各自三臂在同一芯片。观测来自分别取样的培养群体，不能将一个管内的多个条件解释成同一细胞的轨迹。[作者样本表及芯片位置](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119843/suppl/GSE119843_02_pheno_geo_acute.txt.gz)

**定量读出。** 使用提交的 HumanHT-12 v4 表达矩阵。作者先按全体样本的检测概率筛选，再做方差稳定变换与归一化（VSN）。全基因结果按 GPL10558 的无歧义基因符号和基因编号映射，同一样本同基因的已发布探针取中位数。该选择使用注释，不根据历史差的方向筛探针。ZBTB16（7704）注释到 ILMN_1750496、ILMN_2305407、ILMN_2402817，急性实验的处理表保留 ILMN_2402817。FKBP5（2289）注释到并保留 ILMN_1778444。已发表的全队列检测和归一化早于本包的留出，不能称为逐折重做的原始芯片预处理。[实际数值矩阵](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119843/matrix/GSE119843_series_matrix.txt.gz) · [固定平台注释](https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz) · [样本级 VSN 和检测概率](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3384992)

## 另一次实验的洗脱末 RNA

GSE119842 在同一细胞系、相同早期处理与洗脱时程下另行测量了洗脱末的 11 个培养样本（Dex 前史 6、载体前史 5）。它们在急性刺激之前采集，未对应 GSE119843 的逐管时间轨迹。该系列的 GEO 冻存管编号和作者表亦有出入，例如 sample25 的芯片位置均为 8381670033_A，GEO 的管号是 10，作者表记为 1。保留两种编号，以 GSM 标识每次观测，不作逐管连接。两个系列分别预处理，跨期更新可传递两期各自的组内对比，并检查共有探针的方向；绝对 VSN 强度的跨批位移和个体变化无法拆分。[GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119842) · [作者样本表](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119842/suppl/GSE119842_01_pheno_geo.txt.gz) · [洗脱末所在的数值矩阵](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119842/matrix/GSE119842_series_matrix.txt.gz)

## 同一 A549 研究的正交测量

Bothe 等按两段各 4 h、间隔 24 h、100 nM Dex 或载体的方案测得全四格。图 4A 的 RT-qPCR 按 RPL19 归一（n=3）。图 6 的固定细胞 RNA FISH 来自 3 个生物学重复，并显示 ZBTB16 的响应细胞比例和部分细胞的转录本数增加。图 S4 另含洗脱 48 h 及换作氢化可的松的实验。固定后计数不能跨时点追踪单细胞，论文未给出 qPCR/FISH 与 RNA-seq 文库的逐培养对应。已核对的论文归档列出了测序数据和审稿历史，未找到带细胞或培养编号的 qPCR/FISH 原始数表。它们提供同研究内的正交证据；与海马祖细胞实验的跨实验室证据分别计数。[图 4、6 及数据声明](https://pmc.ncbi.nlm.nih.gov/articles/PMC8403771/) · [E-MTAB-9923](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-9923)

## 状态方向能否在独立重复中再现

设在同一后缀与时距下，第 $r$ 个独立培养重复测得前史差 $d_r=\mu+\epsilon_r$。若误差零均值且重复间无交叉协方差，预先固定度量 $W$ 时，来自不同重复的交叉积满足 $E[d_r^\top Wd_s]=\mu^\top W\mu$。这种交叉积去掉同一份样本噪声的平方项。它衡量可重复效应的能量，单独无法确定效应的正负或定位到某个基因。方向检验还需先在训练组固定有向向量，再检查独立培养组的有符号投影。混用样本、共享批次误差或用验证数据选方向，都会破坏这一解释。阈值截去负值会引入向上偏差。实验文献中的跨验证距离给出了该估计的独立推导。[Diedrichsen 与 Kriegeskorte，2017](https://doi.org/10.1371/journal.pcbi.1005508)

预测状态表示用在给定动作序列下可检验的未来观测描述历史。谱方法需要有足够的不同历史和未来实验支撑拟合矩阵的秩。这里在人海马祖细胞上，两个前史共有的后缀只有 Dex。可留出冻存管，检验中态对该后缀 RNA 的一个方向是否可复用。缺失的 Dex→载体臂、其他时距和任意后续序列都无法由一个可重复方向识别。[Littman 等，2001](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) · [Boots 等，2011](https://doi.org/10.1177/0278364911404092)
