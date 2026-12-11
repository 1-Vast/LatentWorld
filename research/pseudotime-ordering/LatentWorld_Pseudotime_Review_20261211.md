# LatentWorld：伪时间与既有预测隐状态研究的整合审查

**日期：2026-12-11，Asia/Shanghai。**

**状态：**已完成本轮原始文献、数据设计、仓库证据审查及数学分析；提出一个可证伪的辅助训练实验。本轮没有新增真实数据训练结果、没有复现论文训练、没有修改或推送 LatentWorld 仓库。本文中的公式分析与实验建议不是生物学有效性证据。

**版本：**本轮所见 research 最新提交为 [`78d6b7e49792a733f4cc5fadd0a08f63aeec3268`](https://github.com/1-Vast/LatentWorld/commit/78d6b7e49792a733f4cc5fadd0a08f63aeec3268)，2026-12-11 15:42:56 中国标准时间；main 核查版本为 [`3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f`](https://github.com/1-Vast/LatentWorld/commit/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f)。

## 1. 研究决定

值得研究伪时间，但目前只把它纳入既有“未来任务决定共享隐状态保留什么信息”的研究，作为可关闭的训练变量。优先问题是：

> 在同样的真实观测、合法时序关联和模型预算下，训练时增加对未来群体进程摘要的预测，能否改善既有预测隐状态的真实未来价值，特别是有限动态监督时的数据效率？

本轮不建立新的伪时间核心架构，也不预设状态必须分解成进度、分支和响应三个子空间。进度是共享状态的候选读出；其是否值得训练，由真实未来任务决定。自然进程、群体特异响应及后续 Action 依然共用现有状态与 Transition。

这修正了此前过早将伪时间、分支和潜在时钟分别列为 P0 的定位。现有证据没有证明它们应该成为三个独立创新模块。即使本轮辅助目标有效，最初应称为训练归纳偏置；只有进一步通过多步状态复用、真实分支与独立泛化验证，才讨论它是否支持更深的状态机制创新。

## 2. 仓库已有证据：无需重新从“加一个时钟”起步

### 2.1 原生路径与进度输出必须区分

main 的 [`src/world/model.py`](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/world/model.py) 以 RNA 初始化隐状态，`step` 接收状态、Action 和真实时间间隔。实际进度工具位于 [`src/world/physical_time.py`](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/world/physical_time.py)。

[`src/tasks/rna_prediction.py`](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/tasks/rna_prediction.py) 的 `predict` 在模型预测后写出 `source_progress_*`；`predict_rollout` 从真实初始 RNA 计算一次 `initial_progress_*` 并复制至该链输出。原生递推继续使用 `initial_state` 与 `advance`。这条执行路径没有因为输出 progress 字段，就让 progress 参与每一步共享状态推进。

`StageClock` 则是在已有实测日程中的起始阶段候选间估计概率，每个候选保留自身状态。它与从单快照学习一般伪时间不是同一个问题。单独的 `PhysicalTimeTransition` 还有固定坐标、残差衰减和时间范围映射等规则；这些不能概括成 native Transition 已经学会了生物时钟。以上结论来自源码，不来自指标反推。

### 2.2 已有“排序正确但未来收益不稳定”的直接实验

来源：[2026-12-02 modal-clock 报告](https://github.com/1-Vast/LatentWorld/blob/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-02-modal-clock-server/REPORT.md)、[执行代码](https://github.com/1-Vast/LatentWorld/blob/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-02-modal-clock-server/run.py)、[完整分数](https://github.com/1-Vast/LatentWorld/blob/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-02-modal-clock-server/scores.json)。

| 最长跨度，RMSE 越低越好 | RNA 开环 | RNA＋Beta 进度 | RNA＋两维随机非线性特征 | 起点 RNA 直达 |
|---|---:|---:|---:|---:|
| Cuomo D0→D3 | 0.33831 | 0.33779 | 0.33635 | 0.30650 |
| Jerber D11→D52 | 0.11296 | 0.11286 | 0.11440 | 0.11528 |

实测阶段成对排序在两套面板均达到 100%，但最长跨度仅在 Cuomo 的 3 个实验中改善 2 个、Jerber 的 7 位供体中改善 3 位。scTIE 只用 D2/D4 标定时，未见 D6 进度反而低于留出 D4。

**证据边界：**这是以实测阶段作弱标签的 Beta 进度与分阶段岭回归原型，不是所有 pseudotime 方法，也不是完整 DynaVelo 或新的共享神经动力学复现。Cuomo 的多条留出历史不等于同样数量的独立培养。它否定的是“排序准确即可推出长期预测收益”这一推断，不能否定所有进程先验。

### 2.3 更准的阶段估计不能突破固定候选输出的限制

[2026-12-04 clock 报告](https://github.com/1-Vast/LatentWorld/blob/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-04-core-validation/clock/REPORT.md) 联合源码和凸包下界诊断表明：在固定候选轨迹输出上，只改变阶段权重，五个队列即使使用事后最优权重仍达不到同输入直达基线。心肌阶段准确率由 75.64% 到 87.18%，预测改善的供体重采样区间仍跨零。

这个界约束的是**当前候选的状态估计、转移和读出共同形成的终点集合**，不能单独归罪于编码器或解码器，也不能外推到更换状态表示之后。小模型训练配置也限制外推。它说明本轮不应只重做一个更复杂的阶段加权器。

补充负证据：[`2026-12-02-latent-time10`](https://github.com/1-Vast/LatentWorld/blob/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-02-latent-time10/REPORT.md) 中，预测中态 retiming 的误差从 0.10633 到 0.10859；[`state-reuse/pulses`](https://github.com/1-Vast/LatentWorld/tree/78d6b7e49792a733f4cc5fadd0a08f63aeec3268/research/2026-12-02-state-reuse/pulses) 的简单 pulse progress 及 action×progress 也未优于动作历史基线。这些结果只限制实际测试过的代理量和实现。

## 3. 文献调研：哪些思想值得借鉴，哪些问题已被研究

以下 DOI 与原文、官方代码分开列于文末。方法审查深度也单独标注，避免将摘要阅读称作复现。

| 文献 | 本轮核实的核心对象 | 对 LatentWorld 的结论 | 读取范围 |
|---|---|---|---|
| DPT，Nature Methods 2016 | 由根节点和扩散图几何定义过程排序 | 可提供局部进程坐标；距离单位不是小时 | 作者原稿公式、正式版本及官方实现说明 |
| Palantir，Nature Biotechnology 2019 | 方向约束图上的吸收概率与终态熵 | 概率依赖所建图和终态集合；不是实测逐细胞路径 | 原文方法与作者正式 PDF |
| scTour，Genome Biology 2023 | 表达→VAE 隐变量、表达→伪时间、latent ODE 及联合重建/匹配 | “伪时间＋隐空间＋ODE”已有先行，不能作为本轮新颖性 | 正式原文架构、目标、方向修正及查询定义 |
| CellRank 2，Nature Methods 2024 | 将多种证据转成图转移矩阵；PseudotimeKernel 注入给定顺序 | 图中一个 Markov step 没有自动对应物理时长 | 原文 Methods 与全文 XML |
| Chronocell，PLOS Computational Biology 2025 | 给定状态图、采样分布及 RNA 产生/剪接/降解模型下的 process time | 借鉴可识别性分析和拒绝不适合连续过程的数据；不能无条件借用识别结论 | 完整方法、采样假设、模型选择与失败分析 |
| CytoTRACE 2，Nature Methods 2025 | 六类 developmental potency 的监督预测及连续分数后处理 | 可作为外部生物知识；不是物理时钟，也不是一般药物响应能力 | 完整训练、划分、模型及后处理 |
| DiffusionOT，Science Advances 2026 | 多时点快照下的随机动力学和最优传输 | 用户截图中的单快照方法介绍属于背景；论文自身使用多时点数据 | 截图来源、原文索引与数据假设；未复现训练 |
| PACE，2026，读取 arXiv v1 | 局部几何、跨时点耦合、可学习桥及全局流蒸馏 | 可研究路径先验的职责；主要缺失中间时点评价不能替代真实未来外推 | 原文方法、桥公式、评估附录；未确认更新版正式接收状态 |
| FSP，ICLR 2026 | 用未来摘要作为辅助预测目标 | 最直接的迁移：让现有状态预测有选择的未来信息 | 正式会议记录、原公式与实验预算说明 |

### 3.1 新颖性排重

scTour 已把观测推断的隐变量与按伪时间积分的状态同时用于重建，并以隐变量匹配联合训练。因此本轮不能再把上述组合重新命名为核心创新。其未见细胞映射、缺失状态插值及跨数据映射，与 LatentWorld 要求的从合法前史开环预测真实动作后续，是不同评价对象。[L3]

Chronocell 的价值在于明确生成过程与采样假设，并允许数据更适合离散簇而非连续过程。把该原则迁移为“没有证据就不启用排序约束”，比把它的时钟直接嵌入所有数据集更合理。[L5]

CytoTRACE 2 的 raw potency 与最终平滑分数应分开。后者涉及类别内排名及邻居信息，跨批次分别运行后的分数差不能直接解释为同样大小的过程推进。其外部训练知识需要记录与预训练、测试数据的重叠。[L6]

### 3.2 与 CV/NLP 已有主线保持一致

FSP 以真实文本未来摘要监督前向表示。可迁移的结构是“选择未来信息作为目标”，而不是强制完整重建未来观测。细胞对应物只能由**真实关联的群体未来观测**构造；任意排序的细胞集合不等于 NLP 的真实后缀。原文包含额外教师计算开销，迁移时要单列教师/图构建预算。[L9]

CV 的 Temporal Cycle-Consistency Learning 用多条真实视频序列学习阶段对应。可借鉴的是跨执行速度的相位对齐，不是把各自排序的细胞当成一段连续视频。该文作为概念参照，本文未复现其损失或将其新增到本轮训练。[L10]

本轮因此只把伪时间当作既有“未来查询”集合中的一种候选摘要，延续先前未来充分性研究。无需再添加独立 Clock、分支网络或 Flow 几何损失。

## 4. 数学上必须区分的对象

| 量 | 含义 | 能否直接互换 |
|---|---|---|
| 物理时间 t、间隔 Δt | 实验采样、培养或处理持续时间 | 作为 Transition 的真实时间输入 |
| process time | 从指定过程入口经历的时间 | 需要共同过程假设及外部尺度标定 |
| pseudotime τ | 依据表达、图、根或先验得到的顺序/坐标 | 只能在支持该坐标的过程范围内解释 |
| Flow 桥参数 s∈[0,1] | 概率传输或生成路径的内部参数 | 即使按 Δt 缩放，也不证明该桥是真实生物路径 |
| 当前状态估计 z⁺ | 截止当前观测与合法历史支持的状态信息 | 接收新观测的入口 |
| 预测状态 z⁻ | 从前一状态经真实动作和时长推进所得 | 其未来价值必须独立检验 |

### 4.1 顺序不识别速度

设一条单调路径的参数为 τ，另一种同序参数为 τ̃=h(τ)，h 严格递增。链式法则给出

\[
\frac{dz}{d\widetilde\tau}
=\frac{1}{h'(\tau)}\frac{dz}{d\tau}.
\]

所有排序关系保持不变，速度却改变。因此排序损失不能确定每小时推进多少，更不保证不同 Action 分别构图得到的坐标可比较。

若现有真实时间动力学是 dz/dt=fθ(z,a,t)，进度仅为读出 τ=g(z)，则

\[
\frac{d\tau}{dt}=\nabla g(z)^\top f_\theta(z,a,t).
\]

一个标量导数只约束向量场的一个投影。许多横向动力学、响应方向和记忆变化仍然无法识别。随机动力学还需要 Itô 二阶项，不能简单把 ODE 链式法则用于所有随机状态。

全局严格单调约束也排斥周期：若沿闭环 dτ/dt>0，返回相同状态时 τ 却须增加，产生矛盾。药物回退、重编程、周期和多过程混合必须允许不施加单调约束。

### 4.2 完美伪时间仍可丢失决定响应的信息

构造反例：观测 X=(s,εr)，s 表示进程，r∈{−1,+1} 等概率、独立于 s，ε>0 很小。令 τ(X)=s，真实自然推进为 s→s+Δ，后续动作 a∈{−1,+1} 的读出为

\[
Y^a=s+\Delta+a r.
\]

若状态仅保留 Z=s，它具有完美顺序且自然推进闭合，但平方损失下最优预测为 s+Δ，误差为 1。完整 X 可恢复 r 并精确预测；真实分支差为 Y⁺−Y⁻=2r，而 Z 无法预测。

一般地，若 Z=F(H)、未来查询 Yq 有有限二阶矩，则最优平方风险满足

\[
R_Z^*(q)-R_H^*(q)
=\mathbb E\left[\left\|\mathbb E[Y_q\mid H]
-\mathbb E[Y_q\mid Z]\right\|^2\right]\ge 0.
\]

伪时间相关性没有控制这个风险差。相同伪时间下对不同 Action 响应不同的状态，不应被合并为同一预测状态。公式是统计结论；真实反事实查询是否可由数据估计，还取决于动作覆盖、实验分配和身份关联。

### 4.3 从表达导出的标签不等于新增测量

在固定训练图、外部模型及所有先验组成的 D 下，若 τ=g_D(X)，则

\[
I(Y;X,\tau\mid D)=I(Y;X\mid D).
\]

它可以改变有限容量模型的优化和信息压缩，但没有增加该观测的测量内容。必须把构图使用的其他细胞、外部 potency 标签和预训练知识包括在条件 D 中；不能把这些知识隐去后宣称“只看一个细胞就增加了信息”。

还需区分同样的 RNA 样本与同样的监督信息：如果原任务只训练少数 programs，而伪时间由完整 RNA 计算，就增加了原目标未覆盖的特征监督。此时应说“同观测、同样本预算”，并为一般几何目标提供同样特征；不能未经审计就宣称信息完全匹配。

### 4.4 群体平均进度可以因选择性生长改变

设 n(x,t) 为未归一化细胞密度，L* 是状态运动算子的伴随，r(x,t) 为净增殖率。若

\[
\partial_t n=L^*n+r n,
\]

归一化密度 ρ=n/∫n 满足

\[
\partial_t\rho=L^*\rho+(r-\bar r)\rho.
\]

在无边界通量及必要可积条件下，对固定进度函数 τ(x)，

\[
\frac{d}{dt}\mathbb E_\rho[\tau]
=\mathbb E_\rho[L\tau]+\operatorname{Cov}_\rho(\tau,r).
\]

即使细胞不沿进程移动，只要较大 τ 的细胞增长更快，平均伪时间也会增加。组成变化可以是有价值的群体预测对象，但不能据此识别个体分化速度。若 τ 本身随时间重新拟合，右侧还会出现读出变化项，使解释更复杂。

### 4.5 图转移与物理生成元并不等价

行随机矩阵 P 的一跳没有天然的小时单位。甚至不是每个离散 P 都能写成实生成元 Q 的 exp(ΔtQ)：例如

\[
P=\begin{pmatrix}0.1&0.9\\0.9&0.1\end{pmatrix},\quad
\det P=-0.8,
\]

而任意实矩阵 Q 都有 det exp(ΔtQ)=exp(Δt tr Q)>0。这个简单反例说明，图概率合法性不能替代连续物理时间语义。它不否定图方法的命运推断用途。

### 4.6 Chronocell 所说明的时间尺度自由度

对 RNA 均值动力学

\[
\dot u=\alpha_\ell(t)-\beta u,\qquad
\dot v=\beta u-\gamma v,
\]

取 c>0，令 t′=ct，α′ℓ(t′)=αℓ(t′/c)/c，β′=β/c，γ′=γ/c，同时采样密度 q′ℓ(t′)=qℓ(t′/c)/c。则状态曲线仅重参数化，混合观测分布不变：

\[
\int p(x\mid\ell,t;\theta)q_\ell(t)dt
=\int p(x\mid\ell,t';\theta')q'_\ell(t')dt'.
\]

固定采样分布、时间域和参数族可以排除这类自由度；这是模型内的识别条件，不是快照数据自身确定真实时钟。以上是对原文可识别性问题的重新推导，不声称新定理。[L5]

## 5. 唯一优先原型：把进程摘要放进既有未来查询

### 5.1 信息流

令 g 为具有真实关联的预测单位，O(g,t) 为其当前群体观测，H(g,t) 为合法历史，z∈Rᵈ 为现有预测状态。用 E/P、T、U、R 分别表示观测编码与预测映射、共享推进、真实观测更新和任务读出。这是研究接口记号，不宣称 main 已完整实现或验证全部接口。

\[
z^+_{g,t}=P_\phi(E(O_{g,t}),H_{g,t}),\quad
\widehat z^-_{g,t+\Delta}=T_\theta(z^+_{g,t},a,\Delta t).
\]

有新实测观测时才进入更新 U(ẑ⁻,Onew)。从预测 RNA 再算出来的伪时间不是新实测证据，不能当作观测更新。

训练集内建立并冻结 τD 及其样本外映射；根、特征、图、尺度和过程适用范围都在划分后确定。对一个真实观测群体 μ，定义少量固定有界统计

\[
S_\tau(\mu)=\left(\mathbb E_{x\sim\mu}[\psi_k(\tau_D(x))]\right)_{k=1}^K.
\]

最小 K 可取 2–4，统计形式在开发期一次确定。可使用固定训练参考分位数坐标和有界基函数，避免把伪时间绝对数值当物理量。不同测试群体不得各自重新拉伸到 [0,1]；样本外支持不足必须标记，不能靠排名强制放入训练坐标。

唯一新增训练目标为

\[
\mathcal L=\mathcal L_{\mathrm{core}}+
\lambda\,\ell\!\left(Q_\eta(\widehat z^-_{g,t+\Delta}),
\operatorname{sg}S_\tau(O^{\mathrm{real}}_{g,t+\Delta})\right).
\]

Q 只能读取该预测状态。训练目标来自真实未来观测；推理时移除 Q。辅助梯度仅流向本轮原本允许训练的 P/T/编码部分；如果状态路径全部冻结而只拟合 Q，就只能检验可读性，不能改变共享机制。各臂使用相同冻结策略，不同时探索联合解冻、Flow、记忆和分支网络。

若损失为平方误差，它学习的是该未来统计的条件均值，不是完整未来分布，也不要求预测状态复现不可提前预测的随机创新。某个中态是否承接后续任务，仍需在该中态实际接入真实后续动作后检验。

### 5.2 这个目标能做到与不能做到的事

它能要求既有状态优先保留一组过程相关的可预测未来信息。收益可能来自目标压缩、梯度重加权或有限样本正则化。

它不能单凭损失下降证明真实方向、物理速度、反事实动作效应或多步复用已识别。若 S(Y)=wᵀY 且 Q 等价于 wᵀŶ，则

\[
\|\widehat Y-Y\|^2+\lambda(w^\top(\widehat Y-Y))^2
=e^\top(I+\lambda ww^\top)e.
\]

这就是误差重加权，是必须保留的简单替代解释。

### 5.3 为什么全局反转伪时间不是有效负对照

对平均进度目标，S(1−τ)=1−S(τ)。令 Q′=1−Q，则

\[
\|Q'(z)-S_{1-\tau}(O)\|^2
=\|Q(z)-S_\tau(O)\|^2.
\]

相应状态梯度相同。直方图反转也只是输出分箱置换。这一原型并未让坐标的正方向成为可识别职责，因此不能用“反转没有降分”判断原型失败，也不能追加约束只为保住“方向机制”的命名。

## 6. 数据审计与使用顺序

| 数据与原始入口 | 支持什么 | 本轮用途 | 必须处理的边界 |
|---|---|---|---|
| Cuomo 2020，[DOI](https://doi.org/10.1038/s41467-020-14457-z)，[Zenodo](https://zenodo.org/records/3625024) | 多供体 iPSC D0–D3，培养/供体级真实时间观测 | 低成本开发，检查阶段内未来差异与监督效率 | 原文 τ 取 top500 HVG 的 PC1；“分化效率”定义为 D3 平均 τ，不能作为独立验证。供体/培养池关联须审计，旧面板只作开发或复核 |
| Jerber 2021，[DOI](https://doi.org/10.1038/s41588-021-00801-6)，[Zenodo](https://zenodo.org/records/4651413) | 多 iPSC 系 D11/30/52，自然分化及末期 rotenone 处理 | 跨供体自然演化的第二系统 | 同一细胞系跨 pool 重复；不能随机拆细胞。D52 untreated 不是自动成立的给药前配对中态 |
| LARRY 2020，[DOI](https://doi.org/10.1126/science.aaw3381)，[GSE140802](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140802) | barcode 支持的早期状态与后续谱系/命运关联 | 检验同进程位置内的命运差异及状态错换 | 全克隆隔离；克隆不是独立母培养；不以未来 fate 决定训练 root 或特征 |
| cHSPCTrack 2026，[DOI](https://doi.org/10.1182/blood.2026033834)，[GSE334867](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867)，[代码](https://github.com/tanaylab/cHSPCTrack/) | 18 供体、7 培养条件，单 founder well 的多次部分取样 | 自然状态传播与条件响应的重点候选 | 原文全时点全条件 metacell 图不能直接作外推输入；分开实测 barcode 及图推断关联。7 条件不等于同克隆真实切换 7 种动作 |
| Waddington-OT 2019，[DOI](https://doi.org/10.1016/j.cell.2019.01.006)，[GSE122662](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122662) | 密集真实时点的破坏性快照 | 时间插值与未来外推分开压力测试 | OT 耦合不是实测谱系；主序列为 GSE115943，pilot 与验证系列应分开；采样标签不自动是独立培养 |
| CellTag-multi，[DOI](https://doi.org/10.1038/s41587-023-01931-4)，[GSE216521](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216521) | 克隆关联的早期状态与较晚命运、跨模态观测 | 可选的独立状态信息诊断 | 跨模态不同细胞经克隆关联，不是同细胞多模态纵向轨迹；2023 在线论文，不能包装成新增 2025/26 数据 |

本轮读取的是论文、实验设计、公开说明与仓库证据，没有重新下载全量表达矩阵并完成样本 ID 审计。因此“候选数据可支持某问题”不等于其所有元数据已经适配训练。正式使用前必须输出 donor/culture/pool/well/clone/time/action 关联表和历史使用清单。

严格留出可能受实验结构限制：例如 donor 与 pool 构成关联图，若要求二者同时不重叠，可能没有足够独立连通分量。届时只能明确缩小泛化命题，不能通过随机拆细胞制造独立测试。

## 7. 最小判别协议

### 7.1 训练前廉价检查

1. **当前信息是否足够。**比较真实当前观测、现有观测状态与伪时间摘要对真实后续任务的交叉拟合读出。实测状态参照是信息诊断，不是有限读出下的理论性能上界。
2. **同阶段内是否有可预测差异。**控制真实时间、Action 和合法背景后检查群体残差；不能仅利用不同采样日的大差异得分。
3. **排序适用范围是否成立。**考察独立方向依据、局部连续性、根敏感性、采样稳定性、细胞周期和 batch 替代解释。bootstrap 稳定不等于生物方向正确。
4. **可否合法匹配。**只有真实关联单位才能做状态错换。单一总体培养没有可交换群体时，明确该项不可执行；若单培养内有实测克隆关联，可以评估该培养内的克隆特异性，但不能宣称跨培养泛化。

### 7.2 四个主实验臂

| 臂 | 辅助未来目标 | 判别职责 |
|---|---|---|
| A | 无辅助梯度进入核心状态路径 | 是否有总收益；可在 stop-gradient 状态上拟合诊断头以匹配头开销 |
| B | 完整未来群体 PT 摘要 Sτ | 待检验变量 |
| C | 训练数据中时间×Action×合法背景的共同均值 m(c) | 收益是否只是阶段/共同响应模板 |
| D | 同训练图或表示上的同维一般几何统计，不用 root 或终态定向 | 是否仅是一般未来特征辅助监督 |

同维、同允许特征、同训练静态池、同真实未来观测、同头容量、同主模型与超参数搜索预算。目标在训练侧标准化，记录各项梯度量级；相同 λ 数值本身不保证相同约束强度。λ=0 必须是合法选择。

C 不允许包含唯一 donor/clone 身份。每层必须有多个真实单位并报告残差方差；只有一个单位时 m(c)=Sτ，C 与 B 退化为同一臂。没有这类支持的数据不能承载“超越共同响应”的结论。

仅当 B 稳定优于 A、C、D，才追加一个粗阶段摘要对照，检验是否需要阶段内细粒度信息。它是归因补充，不是新的核心模块。即使通过，也只能说所选进程摘要有益，不能把效果直接归因于物理方向识别。

### 7.3 状态复用验收复用既有协议

保留原生共享 Transition、低容量/固定生成元、同输入同观测预算强直达、共同响应和保持状态等基线。对训练完的固定模型，使用已有独立 Reader 与真实后续任务开展：

- 匹配时间、动作、背景下的本人预测中态与错换中态。
- 保留/擦除历史，以及保持状态/跳过特异更新。
- 预测中态开环与实测中态重启，更新后继续推进。
- 数据有真实分支时评价分支差，以及不同前史下相同后续动作的差异；自然分化数据不能替代这项验收。

辅助头不能读取未来 RNA、唯一身份或绕过状态的额外动作/时间输入。未来动作后缀只能在相应切点交给 Transition；不能事先写入此前预测状态。如果预测中态被错换或其特异信息被擦除后，后续核心表现不变，则辅助收益不能解释为中态承担了未来职责。

有合法交换单位时，训练标签错换可用固定置换交换匹配背景下的整条纵向残差，保留共同时间趋势。它不能替代固定模型的状态干预。群体内重排细胞不改变均值、CDF 或直方图，属于无效破坏性对照。

### 7.4 数据效率与统计

动态监督预算按有真实关联的培养/供体/克隆链或其已知配对关系计数，不按细胞数计数。各预算共享同一允许静态池，严格排除测试未来细胞；若允许训练单位的未配对未来边缘分布进入静态池，要单列说明，这并不是完全看不到未来分布。

按真实独立实验单位做配对比较和置信区间，随机种子仅评估优化噪声。供体内多培养、pool 与 clone 等结构决定采用哪一级重采样；独立单位太少时报告描述性证据与检测能力，不能用更多 seeds 填补生物重复。

主指标为预先指定的真实未来任务误差/适当概率评分；辅助指标为各跨度、共同响应残差、动作分支差和独立 Reader。PT 排序相关性、内损失和图平滑只作诊断。实用阈值 δ 根据训练/开发侧重复噪声与任务容差，在独立测试揭盲前确定。

### 7.5 去留决定

| 结果 | 合法解释 | 决定 |
|---|---|---|
| 只改善 PT 读出或排序 | 更易读取进程 | 保留诊断，停止核心扩展 |
| B 优于 A，未优于 C | 共同阶段或平均响应重加权 | 保留较简单方案 |
| B 优于 A/C，未优于 D | 一般未来特征辅助监督 | 不保留 PT 特有创新表述 |
| 自然平均预测改善，但群体残差或 Action 差变差 | 压缩了关键响应信息 | 淘汰当前权重/目标，不扩模型掩盖问题 |
| B 超过简单对照，但错换中态无影响 | 收益未归因于状态复用 | 检查捷径与终点头，不升级结论 |
| 跨合法独立单位、低监督预算、开环中态与后续任务均有稳定收益 | 过程相关未来摘要帮助当前核心学习 | 保留为训练支撑变量，继续独立 Action 验证 |

## 8. 与十二个待解决问题的关系

本轮最直接服务于 P0 的“什么信息进入隐状态”和“预测中态是否有后续价值”，并为 P1 的预测性预训练提供单一正交变量。它不直接解决观测滤波、群体特异动力学识别、物理时间标定、Flow 必要性或真实多步反事实。那些能力仍由现有共享 Transition 和合法数据验证承担。

统一性应来自“所有辅助目标都服务于同一个可复用预测状态”，而不是要求所有数据集都有一个相同的伪时间轴。静态成熟组织、强周期、可逆状态或缺少过程方向证据的数据可以不启用该目标；共享核心仍然保持适用。

## 9. 原始文献与官方资源

- **[L1] DPT**：Haghverdi et al., Diffusion pseudotime robustly reconstructs lineage branching. Nature Methods 2016. DOI [10.1038/nmeth.3971](https://doi.org/10.1038/nmeth.3971)。[Scanpy 官方实现](https://scanpy.scverse.org/en/stable/api/generated/scanpy.tl.dpt.html) 为后续实现，不等同原始软件版本。
- **[L2] Palantir**：Setty et al., Characterization of cell fate probabilities in single-cell data with Palantir. Nature Biotechnology 2019. DOI [10.1038/s41587-019-0068-4](https://doi.org/10.1038/s41587-019-0068-4)。[官方代码](https://github.com/dpeerlab/Palantir)。
- **[L3] scTour**：Li, scTour: a deep learning architecture for robust inference and accurate prediction of cellular dynamics. Genome Biology 2023. DOI [10.1186/s13059-023-02988-9](https://doi.org/10.1186/s13059-023-02988-9)。[全文](https://link.springer.com/article/10.1186/s13059-023-02988-9)，[代码](https://github.com/LiQian-XC/sctour)。
- **[L4] CellRank 2**：Weiler et al., CellRank 2: unified fate mapping in multiview single-cell data. Nature Methods 2024. DOI [10.1038/s41592-024-02303-9](https://doi.org/10.1038/s41592-024-02303-9)。[代码](https://github.com/theislab/cellrank)。2026 实践协议 DOI 为 [10.1038/s41596-025-01314-w](https://doi.org/10.1038/s41596-025-01314-w)，不能当作新核心机制。
- **[L5] Chronocell**：Fang, Gorin, Pachter, Trajectory inference from single-cell genomics data with a process time model. PLOS Computational Biology 2025. DOI [10.1371/journal.pcbi.1012752](https://doi.org/10.1371/journal.pcbi.1012752)。[实现](https://github.com/pachterlab/Chronocell)，[论文复现代码](https://github.com/pachterlab/FGP_2024)。
- **[L6] CytoTRACE 2**：Improved reconstruction of single-cell developmental potential with CytoTRACE 2. Nature Methods 2025. DOI [10.1038/s41592-025-02857-2](https://doi.org/10.1038/s41592-025-02857-2)。[官方代码](https://github.com/digitalcytometry/cytotrace2)。
- **[L7] DiffusionOT**：Learning stochastic dynamics and cell-fate landscapes from single-cell snapshots via optimal transport. Science Advances 2026. DOI [10.1126/sciadv.aeb4205](https://doi.org/10.1126/sciadv.aeb4205)。[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13557085/)。本轮未逐文件核查其实现，未据截图推导代码行为。
- **[L8] PACE**：Geometry-Aware Bridge Transport for Single-Cell Trajectory Inference. 本轮读 [arXiv:2605.18587v1](https://arxiv.org/html/2605.18587v1)。[官方代码](https://github.com/AI4Science-WestlakeU/PACE)。arXiv DOI [10.48550/arXiv.2605.18587](https://doi.org/10.48550/arXiv.2605.18587) 不是期刊/会议 DOI；本轮不确认后续版本的正式接收信息。
- **[L9] FSP**：Mahajan et al., Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries. [ICLR 2026 正式记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/693d7541bd31cca2dcb780abfd8d204c-Abstract-Conference.html)，[原文 v2](https://arxiv.org/html/2510.14751v2)。arXiv DOI [10.48550/arXiv.2510.14751](https://doi.org/10.48550/arXiv.2510.14751)。本轮未确认作者正式实现入口。
- **[L10] TCC**：Dwibedi et al., Temporal Cycle-Consistency Learning. CVPR 2019. [CVF 原文](https://openaccess.thecvf.com/content_CVPR_2019/papers/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.pdf)，[作者项目页](https://sites.google.com/view/temporal-cycle-consistency/home)。本轮仅用作者摘要和方法概述支持跨序列阶段对应的概念参照。
- **[L11] 快照识别边界**：Weinreb et al., Fundamental limits on dynamic inference from single-cell snapshots. PNAS 2018. DOI [10.1073/pnas.1714723115](https://doi.org/10.1073/pnas.1714723115)。[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5878004/)，[PBA 代码](https://github.com/AllonKleinLab/PBA)。

## 10. 本轮交付与尚未完成的证据

已交付原始证据与边界、数学反例、数据风险、单一研究假设、实验对照及停止标准。`PROTOCOL.json` 是待执行的研究规格，不是已运行配置或训练日志；`EVIDENCE.csv` 便于后续将审查项逐项更新。

下一项有判别力的实际工作是：选定一套身份关联可靠的开发数据，完成训练侧图与合法切分审计，验证四臂协议是否具有足够的群体残差和独立单位，再运行最小原型。没有这些检查，不应开展更大的伪时间联合模型训练。
