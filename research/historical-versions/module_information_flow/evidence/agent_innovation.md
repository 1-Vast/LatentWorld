# v5 的有限点集能否同时代表位置、尾部和重复观测

2026-11-30。研究对象为抽象数值分布以及带缺列的被动静态观测。使用项目既有验证结果、源码、原始论文和有限分布的确定性枚举。本文把“单点边际”定义为从一批输出中随机取一个点时它服从的分布。

**主判断。** v5 把每批输出的潜空间均值精确固定在位置预测值上。固定均值适合部分代表点任务，但它会改变同一批点之间的关系，有时还会消除原分布的稀有状态。对标准正态，单点分布完全正确时，仅改变批内依赖就能改善仓库使用的 energy 分数。对偏斜的二点分布，即使位置、单点方差和原始生成器都完全正确，采样后的单点分布仍会变差。现有证据支持一项关于**如何归因有限点集生成结果**的评价研究。条件均值加残差、批内居中、相关集合评分和保边际随机取整均有公开先例，现阶段的算法新颖性待证。

## 1. 现有代码锁定了什么

| 实际路径 | 可核验的事实 | 对主张的约束 |
|---|---|---|
| `src/world/objectives.py` 第 100–123 行 | 先用有限目标集合自己的均值构造每个目标残差。训练时还对单步外推残差作批内中心化，再计算解码均值和方差的辅助损失。这里的中心化未乘推断时的尺度因子 | 训练所见残差已经带有有限集合的统计效应。单步外推用到目标插值，辅助损失的数值也受训练和推断路径差异影响 |
| `src/world/generative.py` 第 47–96 行，`src/world/blocks.py` 的 `CrossBlock` | 在常规确定性推断和固定条件下，点查询只与共享条件记忆交互，各次原始独立噪声逐点进入同一个流 | 批内成员的额外依赖可定位到后续批均值操作。对显式提供相关噪声、共享随机条件或随机推断必须另作条件化 |
| `src/world/model.py` 第 88–102 行 | 对 `n>1` 的原始残差先减本批均值，再乘 \(\sqrt{n/(n-1)}\)，最后加位置预测。`n=1` 返回该潜空间位置 | 只减均值的方差收缩公式适用于训练靶残差。默认推断的缩放可以恢复原始生成器的单点协方差 |
| `src/world/generative.py` 第 19–44 行，`src/world/evaluation.py` 第 14–21、334–341 行 | 点进入非线性解码器。主分数包含同一生成批次内的点对距离。确定性位置对照重复同一个点，ridge 对照在抽得的源点上加预测位移 | 完整生成与确定性位置之间的差异可同时来自分散度、读出非线性和有限集合设计。ridge 对照保留自身的点间离散度 |

项目在研究说明第 4.3 节已记载样本均值恒等式、单点协方差、成员负相关、非高斯边际变化及单样本退化。既有实验协议也已要求比较多个输出规模。下面新增的是训练与推断两次中心化的联合推论、同边际而分数不同的闭式反例，以及能保留二点支持的简单构造。[原研究说明](../../../../docs/RESEARCH.md) · [既有实验协议](../../../../docs/EXPERIMENTS.md)

## 2. 从同一原始分布得到三种可分辨的效应

固定全部可见条件、编码和位置 \(a\)，令原始残差 \(U_i\) 独立同分布，协方差为 \(\Sigma\)。对 \(n>1\) 记 \(c_n=\sqrt{n/(n-1)}\)，则 \(Z_i=a+c_n(U_i-\bar U)\)。以下是对算法的数学分析，标准正态和二点例使用恒等读出。

**边际与联合分布。** 每批 \(\bar Z=a\)，单点协方差为 \(\Sigma\)，任意两个不同成员的协方差为 \(-\Sigma/(n-1)\)。若从大小 \(n\) 的已生成点集中截取前 \(k<n\) 个点，其均值协方差是 \((n-k)\Sigma/[k(n-1)]\)。直接要求生成 \(k\) 个点时均值协方差为零。这两个操作在 \(\Sigma\ne0\) 时给出不同的集合分布。即使高斯边际在所有 \(n>1\) 时一致，同一大小的子集与重新生成的小批次也有差异。

**尾部形状。** 沿任意固定方向，若存在有限三阶中心矩及正方差，输出的标准化偏度为原始偏度的

\[
K_n=\frac{n-2}{\sqrt{n(n-1)}}
\]

倍。推导只用独立加权和的三阶累积量可加。把 \(U_i-\bar U\) 展开，一个系数为 \((n-1)/n\)，其余 \(n-1\) 个系数为 \(-1/n\)，各系数三次方求和再标准化即得。\(K_2=0\)，因为第二个点始终是第一个点关于 \(a\) 的镜像，随机抽取的单点必有中心对称分布。\(K_{24}\approx0.93638\)。三阶矩等于零仍可能掩盖高阶差异，因此用完整二点分布作下一项检查。

**训练规模与输出规模相互作用。** 假设每个训练目标集合都是同一条件分布的 \(m>1\) 个独立点，逐点生成器精确取得训练靶残差 \(Y_i-\bar Y_m\) 的边际，暂时略去 v5 的其他损失。这个训练靶的方差已经是总体方差的 \((m-1)/m\)，偏度已乘 \(K_m\)。推断时再作大小为 \(n\) 的中心化及尺度修正，单点方差仍为该训练靶方差，偏度总共乘 \(K_mK_n\)。例如 \(m=n=24\) 时，方差保留 \(23/24\)，偏度保留 \(121/138\approx0.87681\)。这是理想逐点目标的条件推论。项目文件中的 `cap=24` 是上限，实际组长度、额外解码损失、估计误差和解码非线性都能改变实测幅度。[训练定义](../../../../src/world/objectives.py) · [推断定义](../../../../src/world/model.py)

## 3. 两个已核算的反例和一个正向构造

### 正态分布能隔离评分对批内依赖的敏感性

让真实与原始生成分布同为 \(N(0,1)\)，并令 \(a=0\)。比较直接独立抽样与 v5 的居中缩放。二者的单点边际**完全相同**。设 \(d=E|U-U'|=2/\sqrt{\pi}\)。每个居中点到独立真实点的距离分布保持一致，但同一居中批次内两点的距离变成原有距离的 \(c_n\) 倍。仓库 energy 的同批项把对角线计为零。因而对任意相同且独立的目标样本，积分取期望后有

\[
E[V_{\mathrm{center}}-V_{\mathrm{iid}}]
=d\big[(1-1/n)-\sqrt{1-1/n}\big]<0 .
\]

此式也适用于独立固定的任意目标点云在两臂中共用时对生成抽样取期望。它精确指出经验点云距离响应了批内排布。若研究问题是代表点积分，这种差异有实际意义。若研究问题是单点边际，跨**独立生成批次**抽取两个成员估计 \(E|Z-Z'|\) 即可消除这里的依赖。仅移除同批项的对角线仍会保留非对角成员之间的依赖。采用绝对距离的单变量前例和同批均值依赖已有专门分析。[Ferro 原文](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf) · [Roberts 原文第 2–3 节](https://arxiv.org/html/2602.15830v2)

### 稀有二点状态能隔离真实的边际损失

设真实状态 \(Y\in\{0,1\}\)，概率 \(p=P(Y=1)=1/8\)。两臂都获知同一 \(p\)，均有精确的 \(a=p\) 和精确原始抽样器。居中后的 \(Z_i=p+c_n(Y_i-K/n)\)，其中 \(K\) 是本批中 1 的个数。\(n=2\) 时输出只可能取 \(1/8\) 及 \(1/8\pm1/\sqrt 2\)，三个值都离开原支持。离散化或舍入将定义另一条规则。

| 规模 | 正态的同批 V 差，居中减独立 | 二点分布的单点总体 energy，居中对真值 | 二点分布的单点方差 | 二点分布的偏度保留比例 |
|---:|---:|---:|---:|---:|
| 2 | −0.233695 | 0.166065 | 0.109375 | 0.000000 |
| 24 | −0.023258 | 0.024833 | 0.109375 | 0.936382 |

正态列由上式直接计算。二点列使用标准库按 \(K=0,\ldots,n\) 的二项概率穷举，再按 \(K/n\) 和 \(1-K/n\) 混合两个可能的单点位置，以完整点质量计算 \(2E|Z-Y|-E|Z-Z'|-E|Y-Y'|\)，带撇号的一项来自独立副本。两种 \(n\) 均核对了单点方差和解析偏度。独立臂的单点总体 energy 为零。这些数字来自标量分布计算，未使用训练模型权重。

**保留稀有状态的构造。** 若目标是给出 \(n\) 个代表点，可令 \(r=np-\lfloor np\rfloor\)，以概率 \(r\) 取 \(K=\lceil np\rceil\)，其余取 \(K=\lfloor np\rfloor\)，随后均匀置换这 \(K\) 个 1 和其余的 0。每个位置都精确服从 \(\mathrm{Bernoulli}(p)\)，每批均值方差为 \(r(1-r)/n^2\)。对整数 \(K\) 与给定期望 \(np\)，相邻两个整数上的分布达到最小方差，这由 \((K-\lfloor np\rfloor)(K-\lfloor np\rfloor-1)\ge0\) 取期望即可证明。\(n=24\) 时恰有 3 个 1，边际与批均值同时准确。\(n=2\) 时，真实 0/1 集合只能有 0、1 或 2 个 1，硬性要求每批都有 \(np=0.25\) 个 1 与保留支持直接冲突。这个构造属于已知相关随机取整的特例。[Gandhi 等原文 P1–P2](https://www.cs.umd.edu/~srin/PDF/2005/depround-dec05.pdf) · [Wang 与 Wang 定义 2.1](https://sas.uwaterloo.ca/~wang/papers/2011Wang-Wang-JMVA.pdf)

**何时应选择独立抽样。** 如果需要模拟真实独立重复观测组成的一批，正确的 \(K\) 遵从 \(\mathrm{Binomial}(n,p)\)，其批均值方差为 \(p(1-p)/n\)。原始独立抽样满足这一目标。随机取整适合高精度代表点，低估重复批次的变化。两种目标可具有同一单点边际，单点分数无法区分它们。若强行要求不同批量之间可任意截取且每批均值总为同一常数，第 2 节的子集方差公式已经给出了非退化情形的反例。

## 4. 同输入对手与最小下一步

解析比较已固定可见信息、原始分布、位置和读出，因此可定位**采样**效应。要判断项目中“学习形状”的贡献，最小的下一次比较是用抽象合成点集固定一个位置预测器和一个读出，将同一输入上的训练经验残差与冻结的学习残差各运行两次，分别采用独立抽样和当前批内居中，构成 \(2\times 2\)。经验残差只取训练组，同一列可见标签和分层信息向两类生成器同时开放。若训练组本身按批居中，记录训练批大小，并同时报告原始经验分布；否则“经验”一臂已经继承了待辨的训练中心化。相同抽样次数、相同测试点、配对随机种子；估计边际时各臂另用相同预算产生相互独立的两批。

| 要判断的量 | 两臂共用什么 | 改变结论的观测 |
|---|---|---|
| 固定位置下的单点边际 | 相同的每组条件、位置和合成真值。在 `n=2` 与 `n=24` 各做一次，平滑对称分布和稀有二点分布都保留 | 以跨独立批次的总体 energy 估计为主，辅以尾部概率和偏度。学习残差若只在同批 V 分数获益，应把收益归于有限点集的排布 |
| 固定位置下的有限集合效用 | 相同的单点输入分布、同等总点数、同一独立目标集合 | 代表点任务评价积分误差。独立重复批次任务评价批均值变异、计数分布与子集一致性，并按任务语义取相应参照 |
| 恒等读出与非线性读出 | 每组原始残差、位置、读出系数对所有方法相同。先用恒等映射，再用事先指定的非线性标量映射 | 若潜空间边际已相同而解码均值有变化，复核规范化、随机性和样本预算。若边际原来不同，非线性可将形状差异变成读出均值差异，不能从读出均值单独反推位置预测进步 |

最便宜的负对照是相同输入上的独立经验抽样，二点例再加随机取整。若冻结的学习残差在独立批次的边际评分上不优于经验残差，保留采样语义和评分的结果，暂缓“学习到额外形状”的主张。若某一预先声明的抽象组别改善且计算匹配，下一项才是用独立生成参数复核该组别。独立单位是合成总体的独立参数实例或独立重复批次，增加同一批的点数不能增加这两类独立单位。

远程报告中固定数据种子为 71，训练种子为 7、17、29，只有两个留出条件，输出点数为 24。CPU 的 v5 与 ridge energy 为 0.25830、0.16969，CUDA 为 0.28971、0.16969。在实测中 v5 均落后。现有数值由完整模型经训练和非线性解码得到，不能把标量反例的数值从历史差距中扣除，也不能据此判断历史排名会逆转。[远程验证报告，评价口径与合成基准](../../remote_framework_validation/REPORT.md)

## 5. 被动静态观测的独立候选

若目标转为“同一固定坐标跨缺列面板是否仍直接可读”，应先确定哪些量被当前面板实际观测。v5 的固定投影使用可见列的绝对权重总和重定标，再返回数值、可见标记和覆盖率。设完整固定坐标为 \(m=W^\top x\)，其中 \(W\) 已按**完整面板**固定归一化。对只看见列集 \(S\) 的一条记录，数值 \(c^\top m\) 能在任意可能的隐藏列取值下精确核验，当且仅当 \(W_{\bar S}c=0\)。充分性来自所有缺列系数为零，必要性来自只改变一项缺列即可改变其贡献。跨若干面板仍直接可读的空间为 \(\cap_s\ker(W_{\bar S_s})\)。推广到一般线性观测矩阵 \(H_s\) 时，等价条件是 \(Wc\in\mathrm{row}(H_s)\)。[项目投影代码](../../../src/world/programs.py) · [Lenth 的可估线性函数与子空间工具](https://rvlenth.r-universe.dev/estimability/doc/manual.html)

取 \(m_1=(x_1+x_2)/2,\ m_2=(x_2+x_3)/2\)。一个面板缺 \(x_2\) 时，\(m_1,m_2\) 单独都存在多个可能值，而 \(m_1-m_2=(x_1-x_3)/2\) 仍由可见数据精确决定。当前子集重标定分别给出 \(x_1,x_3\)，直接相减会得到完整对比的两倍。在该例，乘回对应的覆盖率即可恢复完整分母下的可见部分。对一般有符号且重叠的固定坐标，也有 \(\mathrm{coverage}_k\times\mathrm{subset\ value}_k=\sum_{g\in S}W_{gk}x_g\)。只要 \(W_{\bar S}c=0\)，带权组合就等于完整对比。现有两个输出已经给足这项计算所需的信息。[固定投影实现第 29–44 行](../../../src/world/programs.py)

该候选适合做**评价口径和面板可比性**研究。相同输入的最强对照是直接从共同可见原始列按完整固定权重计算相同对比，并与“值乘覆盖率”核对，两者在理想精度下完全相等。共同可估空间秩为零时，应报告秩和待估坐标数量。评估剩余方向的插补精度需要单独的完整静态参照和预先冻结的遮盖方式。线性可估性和求可估子空间已经由 Lenth 等实现，在已测方向与学习剩余方向之间保持数据一致也有成熟逆问题方法。此候选在项目中的贡献取决于现有面板误差重新归类后能改变哪项实证判断。[Lenth 官方文档](https://rvlenth.r-universe.dev/estimability/doc/manual.html) · [Schwab、Antholzer 与 Haltmeier 方法原文](https://arxiv.org/pdf/1806.06137)

## 6. 最接近的原始来源与检索边界

下表的 P 表示已阅读列出的原文节段，未以全文精读名义覆盖其余内容。源码、论文先例、解析推导、数值枚举及历史训练结果分别归因。

| 原始材料与阅读范围 | 已覆盖的方法主张 | 对项目证据的影响 |
|---|---|---|
| [Mardani 等，2025，*Residual corrective diffusion modeling for km-scale atmospheric downscaling*](https://doi.org/10.1038/s43247-025-02042-5)，P，方法中的条件均值分解与式 (1) | 回归条件均值，然后使生成模型学习剩余分布 | “均值加生成残差”已有明确先例。其条件均值残差与每组有限样本均值残差有具体区别 |
| [Wang 与 Wang，2011，*The complete mixability and convex minimization problems with monotone marginal densities*](https://sas.uwaterloo.ca/~wang/papers/2011Wang-Wang-JMVA.pdf)，P，定义 2.1 与命题 2.3 | 固定边际下使若干变量的和为常数称为完全混合性。两项情形等价于中心对称，命题 2.3(3) 还涵盖有理参数二项分布的一类可行构造 | 恒和约束和二点例的基本可行性都有直接先例。本文将它们与 v5 的线性投影作同输入比较 |
| [Ferro，2014，*Fair scores for ensemble forecasts*](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf)，P，摘要、定义及关于成员依赖的讨论 | 有限集合的公平评分依赖联合抽样结构 | 相同点数不足以保证对不同依赖结构的边际比较公平 |
| [Roberts，2026-10-26，*Ensemble-size-dependence of deep-learning post-processing methods that minimize an (un)fair score*，预印本 v2](https://arxiv.org/html/2602.15830v2)，P，§2 式 (9)、附录 A.1 式 (14)–(18) 与 §4。原始校准文献为 [Van Schaeybroeck 与 Vannitsem，2015 年卷期](https://doi.org/10.1002/qj.2397)，A，作者摘要 | 式 (9) 用集合均值和各成员对均值的偏离作仿射组合。固定条件，把其系数取为位置常数、零均值系数及 \(c_n\) 就得到本文核查的输出变换 | 该采样仿射式本身有直接先例。文中的标量 CRPS 与这里的标量距离项有关。其公平性修正有相应假设，未用于项目的非线性多维读出 |
| [Mak 与 Joseph，2018，*Support Points*，作者公开稿 v7](https://arxiv.org/pdf/1609.01811)，P，摘要、引言及能量距离构造 | 选择代表点，使其经验分布逼近目标并控制积分误差 | 同批经验距离改善可以有实际价值，应以代表点任务解释 |
| [Gandhi 等，2006，*Dependent Rounding and its Applications to Approximation Algorithms*](https://www.cs.umd.edu/~srin/PDF/2005/depround-dec05.pdf)，P，§1 中 P1、P2 | 保留边际期望，令邻接和只取原和的上下相邻整数 | 星形图即涵盖本文的二点随机取整对照 |
| [Lenth 与 Dumelle，*estimability* v2.0.0 作者文档](https://rvlenth.r-universe.dev/estimability/doc/manual.html)，P，`is.estble` 与 `estble.subspace`。[Schwab 等，2018 原文](https://arxiv.org/pdf/1806.06137)，P，§2 零空间网络 | 前者检查行空间可估性及可估子空间，后者把学习到的修正限制在观测算子的零空间 | 静态研究能提出项目的读数契约和可证伪的面板检查。行空间/零空间计算已有直接来源 |

检索使用原生 `web.run`。抽象数值方向采用无年份下限的定向查新，于 2026-11-30 核对上述版本。三个问题轮次分别涉及生成、评价与已知等价构造。同一论文的 HTML/PDF/作者版本只计一项。网页检索接口未给稳定的全库命中数，故未换算召回率。

| 问题轮次 | 实际检索用语摘录 | 结果或保留的缺口 |
|---|---|---|
| 1，现有条件生成和集合一致性 | `exchangeable projective consistency point cloud generative models finite sets subsampling marginal distribution variable cardinality neural processes Kolmogorov consistency point cloud flow`；`CorrDiff kilometer scale generative diffusion downscaling residual conditional mean Mardani mean regression diffusion original article equation two step` | 出版社和作者预印本核实 CorrDiff。集合一致性采用源代码导出的子集协方差直接证明，未把相关模型名称作为独立的创新证据 |
| 2，可能推翻采样和评分创新的先例 | `Ferro fair scores for ensemble forecasts dependent members exchangeable energy score fairness paper`；`complete mixability constant sum random variables identical marginal central symmetry n=2 complete mixability Wang Wang joint mixability original paper`；`Support Points Simon Mak Joseph 2018 PDF energy distance empirical distribution representative points original Duke arXiv` | 核对作者论文、正式出版页与 Roberts 原文中的中间公式。另检索多次观测误差分布与三重差分的辨识，只作旁支，不为缺少证据的总体偏态恢复提出方法主张 |
| 3，保边际对手与静态线性等价 | `dependent rounding Gandhi Khuller Parthasarathy Srinivasan 2006 marginal sums floor ceiling dependent rounding degree preservation probability original author PDF`；`estimability package Lenth estimable function null space row space linear combinations missing cells original paper estimability R journal Lenth estimability tools general linear models`；`Schwab Antholzer Haltmeier deep null space learning inverse problems projection data consistent original null space network decoder exact measurements SIAM arxiv` | `CRAN` 作者文档、作者手稿及 arXiv 方法段确认已知对手。部分 HTML/自动提取定位未返回段落时，改用作者 PDF 或可读正式版本 |

这是既有项目的定向方法审查。未系统追全引文图、OpenAlex 与 OpenReview 全库，也未做训练、发表基线复现、真实响应评估或多维相关成员评分理论的穷尽性查新。已有先例足以排除本报告涉及的基础算法原创性，后续能否形成方法贡献取决于对明确统计对象的新增结果和同输入对照。

本次工作按用户要求记录 Astra MAX 为**请求设置**。本工作者可核对的本地文件与工具结果未提供独立的服务端有效模型、思考强度回执，此处的**实际设置未独立核验**。源码复核 SHA-256 前 12 位为 `model.py ebc5b85abc9a`、`objectives.py 7bb9948d50cb`、`generative.py d4d9f7214c67`、`evaluation.py b09fae193d72`、`programs.py a76542f437f8`、`remote_framework_validation/REPORT.md d41942cf1f6e`。
