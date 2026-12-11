# R7–R10 外部实测功能排序

2026-12-02。先完成MIX-Seq与作者外部敏感性标签的七药leave-one-drug-out研究，随后在R10追加官方PRISM同量纲HTS功能筛选。后者已能评价同细胞、同模型、固定三候选的新药功能命中。共享PCASuccessor未显示优势，直接RNA中介的探索性命中较高。正式远端结果与独立验算由协调者保存于server目录，以下明确区分早期标签与追加功能测定。

## 来源与固定数据

使用从 `datatset/MIX-Seq/10298696.zip` 原样来源提取的 `../evidence/mixseq-expt10.npz`。676条八药×细胞系连接，包含64基因同期DMSO群体状态、24h处理后群体状态、作者 `sens=1−AUC_avg`、药名与DepMap细胞键。外部功能标签来自作者PRISM/GDSC汇总，独立于RNA测量，且不是同孔同剂量的viability。对应细胞/条件计数与原始功能分量见evidence/mixseq-pairs.csv，提取与身份回执见evidence/mixseq-receipt.json。

作者Methods对同一药在PRISM/GDSC间进行细胞系方向的分位数统一再平均，因此不同药数值不能按同剂量绝对杀伤比较。原论文主要分析同药的细胞系敏感性差异。当前保留这种语义。[MIX-Seq原文](https://doi.org/10.1038/s41467-020-17440-w) · [作者公开归档](https://figshare.com/articles/dataset/MIX-seq_Data/10298696)

作者文件AZD5591与补充表AZD5991有拼写冲突，未完成结构身份归并，主结果排除该药。PubChem官方API对其余七药取回SMILES与InChIKey，来源逐条存chemistry.json。最终594行、91细胞系。固定64基因由提取者在功能评分前定义，不按activity选特征。候选细胞系因缺失标签而每药不同，逐药候选数与全结果见results.json。

## 共同预测与划分

七个fold各留一个完整药，训练其他六药。所有测试药后RNA与activity均不进入拟合。推断仅用该药Morgan指纹和对应细胞的实测同期DMSO状态。同期DMSO代表匹配未处理群体，处理前同细胞个体状态不可由它确认。

结构指纹为Morgan radius2、256bit；条件为固定seed832随机投影8维。直接对照包括Tanimoto KRR、结构×source RBF乘积KRR、ExtraTrees（100树、最小叶5）、其他训练药同细胞系activity均值。KRR λ=1。RNA中介下游为训练真实RNA→activity的固定Ridge，测试只输入预测RNA。模型超参数均未据功能结果调优。

主要排名每留出药内跨细胞系。真实hit为该药候选中activity最高20%，人数向上取整；Top1为预测第一名命中率，Hit3为前三名中的真实hit比例。预测或真实边界并列均匀分配选择份额。七药等权，fold不视作独立供体。regret使用同药尺度，仅按该药内部最优减所选值。

## R7，直接结构与状态强基线

| 方法 | Top1命中 | Hit3 | 同药regret |
|---|---:|---:|---:|
| 结构Tanimoto KRR | 0.207057 | 0.207057 | 0.446206 |
| 结构×药前状态KRR | 0.142857 | 0.333333 | 0.401406 |
| ExtraTrees结构＋状态 | 0.142857 | 0.285714 | 0.409394 |
| 训练其他药的细胞系平均 | **0.714286** | **0.428571** | **0.260568** |

结构only在同一药的所有细胞系预测相同，所以并列期望恰为候选hit率，不能以键顺序假装识别细胞差异。细胞系平均依赖训练药在同cell的功能标签，是本任务部署可用的强参照。它不具备新细胞外推能力，当前任务也未留出细胞系。

## R8，共同状态转移及直接RNA中介

共享实现来自 `../dynamics/successor.py`，PCASuccessor使用source PCA rank16、ridge1、shrink0.5，以药物条件加性均值与共享状态斜率预测24h表达。对照为相同source和条件的直接Ridge预测RNA，再接相同训练真实RNA功能读出。

| RNA中介 | Top1 | Hit3 | regret |
|---|---:|---:|---:|
| PCASuccessor预测RNA | 0.285714 | 0.190476 | 0.417939 |
| 同输入直接RNA预测 | 0.142857 | 0.190476 | 0.459916 |

两者Hit3相同并低于直接结构×状态及细胞平均。只有七个药，Top1的2/7相对1/7差异不能支持稳定胜出。逐fold预测RNA RMSE只用于评价误差，没有回填测试实测RNA。一次24h端点不构成真实时钟多步rollout。

## R9，RNA对应负对照

训练RNA整行固定seed832置换，破坏source/药条件与反应对应，再拟合同一个PCASuccessor与原训练真实RNA功能读出。该置换不保持drug或cell分组，属于整体对应破坏诊断。

| 方法 | Top1 | Hit3 | regret |
|---|---:|---:|---:|
| 正确对应successor | 0.285714 | 0.190476 | 0.417939 |
| 训练RNA行置乱 | 0.142857 | 0.238095 | 0.440808 |

正确对应在Top1和regret较好，Hit3却更差。现有负对照没有一致支持预测中间状态的必要性。只一个固定置乱，不能当作显著性检验或完整随机化分布。

## R10，状态删减与常数参照

将测试中介统一替换为训练source平均状态，经同一个训练RNA→功能读出，输出对留出药的所有cell相同。其Top1与Hit3均为0.207057，regret0.446206。这一状态删减与结构only具有相同并列期望。successor Hit3低于常数参照，当前中介没有整体功能筛选优势。

相同cell的其他训练药平均标签仍明显最强。结果提示当前资源的共同敏感性方向较有预测力，不能据此把该方向解释为特定药物机制或个体因果效应。真实功能来源的标准化也限制跨药比较。

## 作者合并标签的跨药比较边界

代码另存同细胞内跨药OOF排序，其中直接RNA中介表面Hit3很高。但各药敏感性尺度分别统一，且每个药预测来自不同训练池，跨fold校准也可能产生药物截距差。因此该附加结果不作为绝对药物活性发现证据。为同模型枚举留四药并不能解决标签不可比，该数据仅用于同药的跨细胞系分析。

上述限制针对作者合并标签。随后获得官方PRISM同一HTS原始量纲，追加研究如下，不再用逐药分位数标签评价跨药命中。

## R10追加，同细胞跨药绝对功能主检验

采用官方19Q4 primary-screen replicate-collapsed logfold-change，仅exact screen_id=HTS、dose=2.5 µM。六药为Afatinib、Everolimus、Gemcitabine、JQ1-(+)映射JQ1、Taselisib、Trametinib。Prexasertib未exact匹配，AZD冲突不纳入。以DepMap ID连接，多个row指向同cell时先同条件平均。官方readme说明测量经控制归一化与批次处理，原输出为相对阴性控制log2FC，避免作者逐药分位数尺度问题。

六药PRISM注释结构经ChargeParent标准化后完整InChIKey与PubChem登记全部一致，保留立体键核对。注释SMILES存在尾随逗号列表格式，prepare_functional.py按非空分段读取，未改写分子。结构及原文件哈希、Broad batch键存functional-data.json。最终496个有实测RNA与功能连接的记录。

枚举六药留三药、训练余三药全部20种组合。同fold每个cell只纳入三个留出药都有实测功能的候选集，每组三个药，推断用同一套该fold模型。固定hit为实测 `log2FC<=−1`，以预测活性越高越优排序。Hit@1与Hit@2均指预算内命中的**个数**，后者范围0–2。并列用均匀选择期望。先fold内cell等权，再20fold等权。共1,410个fold–cell候选组，其中914组同时存在hit与非hit，作为有分辨力子集。重叠fold不视为1,410个独立实验。

主结果采用新服务器的独立运行。用行级分数、药物身份、分组及原功能读数逐折复算，核对了 20 种组合、完整候选组和混合命中组。 [正式评分](server/functional-results.json) · [逐行分数](server/functional-predictions.npz) · [独立复算脚本](verify.py)

| 模型 | 全组Hit@1 | 全组Hit@2 | 混合hit组Hit@1 | 混合hit组Hit@2 |
|---|---:|---:|---:|---:|
| 结构KRR | 0.290081 | 0.593950 | 0.378977 | 0.788382 |
| 结构×source KRR | 0.352331 | 0.617737 | 0.460158 | 0.816997 |
| ExtraTrees | 0.274028 | 0.600315 | 0.355346 | 0.789678 |
| PCASuccessor | 0.269249 | 0.573180 | 0.382175 | 0.775212 |
| 直接RNA中介 | **0.473353** | **0.734972** | **0.630441** | **0.970990** |
| RNA置乱中介 | 0.242028 | 0.636874 | 0.354599 | 0.852915 |
| 同预算随机 | 0.327571 | 0.655143 | 0.435586 | 0.871172 |
| oracle | 0.696499 | 0.941118 | 1.000000 | 1.306758 |

训练其他药cell-average在同一个cell内对所有留出药相同，期望命中精确等于随机。mean_source下游也统一成单次常数计算再广播，保证数值误差不会人为打破理论并列。此修正不改变其他臂。

每fold的结构、source和RNA模型训练均排除全部三个测试药的RNA及功能标签。RNA中介用训练真实RNA拟合功能读出，再输入测试预测RNA，未回填测试RNA。功能与RNA跨独立数据源，只有化合物母体与细胞系层面的连接，RNA为24h、各药作者剂量，PRISM为固定2.5 µM且不同功能观察时长。它支持跨测定条件的离线关联筛选，不能解释为同一培养孔的RNA机制中介因果效应。功能标签与 RNA 来自不同实验，其时间关系不能从连接键推断。

直接RNA中介在本次六药、固定特征与固定参数中优于随机及直接结构对照，属于可复验候选。PCASuccessor差于随机，不支持共同转移在该筛选任务上有功能收益。只有六个化学实体，三训练药到三留出药的条件外推高度受支持范围限制，20组合共享样本，尚需新药集合确认。没有优化任何实验动作或药物工艺。

### 加性结构限制与个体化解释

两种RNA预测器在本轮固定配置中均为source与条件的仿射函数，后接线性RNA→功能读出。因此每fold的功能预测可以写成 `f(x,a)=u(x)+v(a)+b`。对同一细胞的两个候选药，source项相消，排序只由药物项决定。同期DMSO输入随药物行重复且同cell一致，这个结果尤其直接。即使不同细胞的预测分数偏移不同，也不能据此声称候选药次序按个体状态改变。

所以直接RNA中介较高Hit@K支持的是本fold共享药物次序与真实功能标签的匹配。它尚不支持细胞特异的药物交互、个体化筛选或RNA中介因果机制。乘积核与树具备交互表达能力，但本表没有显示稳定超过这个加性模型。需要逐fold比较不同细胞真实最佳候选异质性和模型排名是否随状态改变，协调者的interaction核验另行保存。

### 结果后追加，一步补回PCA正交条件位移

按协调者预设要求固定原六药20fold、rank16/ridge1/shrink0.5。只在训练侧计算 `B=pinv([1,condition_train])@(rna_train-source_train)`，在原一步预测中加上 `[1,condition_test]@B` 的PCA正交分量。相同训练真实RNA→功能Ridge读出不变。独立脚本complement.py输出逐fold两臂RNA RMSE、逐行功能分数及命中。

| 一步版本 | 全组Hit@1 | 全组Hit@2 | 混合组Hit@1 | 混合组Hit@2 | fold等权RNA RMSE |
|---|---:|---:|---:|---:|---:|
| 原PCASuccessor | 0.269249 | 0.573180 | 0.382175 | 0.775212 | **0.309196** |
| 补回正交条件位移 | **0.340396** | **0.676962** | **0.475659** | **0.912752** | 0.329503 |
| 同预算随机 | 0.327571 | 0.655143 | 0.435586 | 0.871172 | — |

补回后功能命中有所改善，RNA总体误差反而变差，两个读出应分别评价。功能表现仍低于直接RNA中介，不能据此确认共享状态斜率有增益。新增位移只依赖药物条件，仍保持上述加性分解，无法产生细胞特异候选排名。这是原结果后追加的结构诊断，未增加独立测试数据。

新服务器已独立重新拟合这两种方法，逐行分数在本地复算。两臂、两种预算、完整候选组和混合命中组的汇总均一致。 [服务器评分](server/complement-results.json) · [逐行分数](server/complement-predictions.npz)

复算命令为 `python screen/prepare_functional.py` 和 `python screen/functional.py`，从研究根运行。输入官方CSV位于项目datatset/PRISM-19Q4与evidence小包，后续Linux仅需functional.npz、chemistry.json、两个脚本、run.py和共享successor.py。functional-results.json含逐fold–cell命中、随机及oracle，functional-predictions.npz含逐测试记录的fold、drug、cell、log2FC与8臂原始分数，支持独立重算。旧七药results.json未覆盖。

## 复现与便携

```bash
python screen/run.py --data evidence/mixseq-expt10.npz
```

从本研究目录运行以上命令。Python、NumPy、scikit-learn、RDKit、threadpoolctl 及相邻的共享转移脚本即可从小包重放。新服务器的七药预测保存在 [server/predictions.npz](server/predictions.npz)，六药固定候选的独立验证可用 `python -B screen/verify.py` 运行。

筛选为六个已测化合物的回顾性、整药留出比较。验证新的化学实体和新的细胞系仍需独立测试集。
