# LatentWorld：共享隐空间转移核心模块专项设计

**日期：2026-12-11（Asia/Shanghai）**  
**research 基准：ba662476a0b4075d854adfbaa41911d2b10bda91**  
**main 代码基准：3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f**  
**本轮交付：原始文献审查、实现复核、单一候选机制、数学边界、训练与评价协议、已运行数值探针。**  
**没有完成：新生物数据上的神经网络训练、独立泛化确认、核心创新成立的实验认定。**

## 1. 决策

本轮只推进一个核心候选：

> **共享群体转移中的响应保持联合状态压缩。**

它包含同一个转移内部的两个必要操作：将当前联合隐状态分布推进至下一真实时刻；在固定状态预算下，保留多个真实后续动作需要的信息。研究对象始终是可复用 Transition，Encoder、Reader、压缩求解器均服务于它。

明确的科学假说是：部分当前候选把同一细胞内的跨程序联合信息压成独立边缘或少量低阶坐标；后续动作的非线性响应可能依赖被删除的联合信息。因而，终点或边缘分布预测改善，仍可能与群体特异响应方向错误并存。

这不是已经验证的根因。尤其不能从数学反例直接推断真实数据必然需要高阶分布。若均值、协方差或少量确定性响应统计量已足够，保留更简单的状态。

以下做法不作为本轮独立创新：JEPA 更名、Transformer 替换、增加 rollout loss、增加 SDE 噪声、有限时距网络加 semigroup loss、通用粒子压缩、只增加参数。当前新颖性仍是待检验的方法假说；不能声称“首次提出预测性压缩”或“首次提出分布世界模型”。

## 2. 当前仓库的三个关键事实

### 2.1 独立 program 概率流确实删除了联合结构

[Action-Conditioned Distribution Flow 协议](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/multistep-intervention/2026-12-11-action-conditioned-distribution-flow/PROTOCOL.md) 明确采用每个程序各四箱、各自的相邻交换生成元，并注明没有建模程序间联合分布。

这提供了一个具体研究缺口，但不能据此说整个 LatentWorld main 模型只能表示独立边缘。main 已有动作与状态交互、非对角混合和递推；新实验应与其实际实现比较。

### 2.2 SUM-seq 的联合秩输入仍在，不能笼统认定其联合信息不可恢复

[原始导入代码 source.py](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/multistep-intervention/2026-12-11-independent-branch-transfer/source.py) 按 cell pivot 得到核数×五程序的秩矩阵；[sum_flow.py](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/multistep-intervention/2026-12-11-independent-branch-transfer/sum_flow.py) 的 load_panel 保留该矩阵，cdf 函数才取各程序的三个边缘阈值。

因此，五程序联合秩、联合阈值事件可研究；原始 AUCell 幅度及完整转录组不能从这些秩恢复。公共秩使用全队列，需要在每外折仅用合法训练孔构造 ECDF，将秩转成训练参考分位，避免使用全队列秩间距；保留 ties，不能据此恢复幅度。

更重要的是，数据没有真实刺激前切点。终末静息姐妹孔不能成为前态。该面板可做联合信息与压缩的开发审计，不能独自证明真实多段干预 Transition。

### 2.3 DLA 已有联合四态，新的假说必须超出该基线

[landscape.py](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/information/2026-12-11-landscape-finite-horizon/landscape.py) 逐 CSV 行读取 Olig2、Nkx2.2、Pax6、Sox2 四个同细胞通道；四态由 Olig2×Nkx2.2 四象限构成。此前 Pax6/Sox2 第五类是在双低门内再分箱，不能把该结果解释为连续四通道联合状态已被全面否定。

本轮的增量只能是四通道连续联合信息、门内依赖与响应保持转移，而不是重新发现二标记联合四态。两批日期以及后续已使用日期都属于开发证据，不重新命名为独立确认。

相关已有阴性证据仍成立：[Predictive Partition](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/shared-hidden-state/2026-12-11-predictive-partition/REPORT.md) 中未来划分改善部分预测，但闭合项没有独立增益、强直达更好；[Observable Branch State](https://github.com/1-Vast/LatentWorld/blob/ba662476a0b4075d854adfbaa41911d2b10bda91/research/multistep-intervention/2026-12-11-observable-branch-state/PROTOCOL.md) 已做真实分支相关线性方向与冻结流 Jacobian 方向。不能把它们再次包装为新候选。

## 3. 2025–2026 原始文献：迁移机制与边界

本节主体为已核实正式主会论文，并非把预印本统称为顶刊。官方页面未提供会议 DOI 时不补造 DOI。

| 文献 | 已核实身份与机制 | 本轮迁移决定 |
|---|---|---|
| [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) | ICML 2025；冻结局部 patch 表征后学习动作条件共享预测器；[论文](https://arxiv.org/pdf/2411.04983)、[代码](https://github.com/gaoyuezhou/dino_wm) | 保留状态内部结构并使用强共享预测器；图像 patch 身份不等于未配对细胞身份。 |
| [CompACT / Planning in 8 Tokens](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_Planning_in_8_Tokens_A_Compact_Discrete_Tokenizer_for_Latent_CVPR_2026_paper.pdf) | CVPR 2026；冻结语义特征、少量紧凑 token、独立生成解码；[原文 HTML](https://arxiv.org/html/2603.05438v1)、[代码](https://github.com/kdwonn/CompACT) | 控制状态预算，并让所保留信息承担后续预测职责；不照搬八 token，也不把固定任务最优动作编码当通用状态。 |
| [Compositional Planning with Jumpy World Models](https://proceedings.mlr.press/v306/farebrother26a.html) | ICML 2026；多策略、多时间尺度占用分布及一致性；[原文](https://arxiv.org/html/2602.19634v1) | 作为最邻近强基线。其几何停时分布不等于确定小时数的状态；一般的长跳和组合已非空白。 |
| [TD-JEPA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d158f054ff0cb83397367234899db07-Abstract-Conference.html) | ICLR 2026；TD 训练多 policy 的长期 latent predictor；[正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/3d158f054ff0cb83397367234899db07-Paper-Conference.pdf) | 直接保存预测查询向量是必须保留的基线；折扣未来特征不能直接作为某一物理时刻的细胞状态。 |
| [MeanFlow](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6d13e085b79d454da5910e4ca82a3d9d-Abstract-Conference.html) | NeurIPS 2025；DOI 10.52202/085713-2534；区间平均速度和瞬时速度的恒等式 | 迁移有限时距参数化。人工生成时间及插值速度不提供细胞物理时间监督；本轮不搬其 JVP 目标。 |
| [Gated DeltaNet](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html) | ICLR 2025；NLP 矩阵记忆的遗忘与定向误差写入分离；[代码](https://github.com/NVlabs/GatedDeltaNet) | 仅吸收“信息操作应有明确方向和职责”；新观测更新留作正交变量，不替代本轮 Transition。 |

补充审查：

- [PLDM，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e7cf447f21cd11c846463affefce665-Abstract-Conference.html)，DOI 10.52202/085713-1465：共享局部动力学可组合短片段，但仍依赖训练数据覆盖相应局部状态—动作边。
- [Self Forcing，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html)，DOI 10.52202/085713-5576：训练时使用自生成前缀的思想在仓库 rollout-supervision 中已有实现。其教师分布蒸馏不是新增真实生物轨迹。
- [FLAM，ICML 2026](https://proceedings.mlr.press/v306/wang26gs.html)：因子化 latent action 不意味着生物程序彼此独立；从未来状态推断 latent action 也不能成为部署输入。
- [Temporal Straightening，ICML 2026](https://proceedings.mlr.press/v306/wang26n.html)：局部曲率正则服务规划几何。细胞循环、分支和动作切换不能无条件拉直；本轮不设为默认约束。
- [Variational JEPA，ICML 2026](https://proceedings.mlr.press/v306/huang26ba.html) 与 Meta V-JEPA 2 是不同工作。概率 latent prediction 是已有邻近框架；本轮没有把其全文未核实的新增正式版实验当作依据。

两个有判别力的原文细节：

DINO-WM 的 PushT 消融中，CLS 状态为 0.44，patch 状态为 0.90；这支持局部信息的重要性，但二者信息量不相同，不能宣称纯参数化归因。它仍用 teacher forcing 训练。CompACT 的冻结视觉编码器消融 ATE 为 1.330，不冻结为 1.472；16 token 的时延 5.78 秒，784 token 基线 178.78 秒，但后者 ATE 1.262 更好。可迁移的是性能与预算取舍，不是宣称压缩在所有指标都最优。

## 4. 决定性数学问题

### 4.1 均值和边缘都可能与后续动作不相容

设单细胞联合隐状态 \(z=(x,y,z_3)\in\{-1,+1\}^3\)。群体 \(\mu_+\) 均匀分布在 \(xyz_3=1\) 的四个点，\(\mu_-\) 均匀分布在 \(xyz_3=-1\) 的四个点。

它们的单变量边缘、均值和协方差都相同，但三阶联合矩分别为 \(+1,-1\)。若真实后向响应为

\[
v_A(z)=\frac{1+xyz_3}{2},\qquad
v_B(z)=\frac{1-xyz_3}{2},
\]

则两个群体对 A/B 的期望结果分别为 (1,0) 和 (0,1)。因此，独立 program 边缘或 Gaussian 状态发生不可修复的碰撞。

该反例只证明需要某种三阶信息，不能证明需要完整随机模型：一个额外的确定性三阶统计量就足够。后续实验必须包括这种简单替代。

更一般地，非线性后续作用下通常有

\[
\mathbb E[f(Z)]\ne f(\mathbb E Z).
\]

只有仿射转移、线性读出等特定条件下，均值推进才足够。反之，增加分布也不能恢复 encoder 从未保留的合法历史。

### 4.2 主候选的状态与接口

\[
S_t=(\mu_t,c_t),\qquad
\mu_t=\sum_{i=1}^{K}w_i\delta_{z_i},
\quad w_i\ge0,\quad\sum_iw_i=1.
\]

每个 \(z_i\in\mathbb R^d\) 是一组共同出现的联合坐标。原子表示群体异质性，不是逐细胞身份，也不是参数不确定性的 Monte Carlo 样本。\(c_t\) 只存合法的已知背景、真实年龄等；任何持续缓存都计入状态大小。

固定 \(c\) 或把它纳入充分状态，定义共享有限时距核

\[
\widetilde\mu_{t+\Delta}
=\mu_t\widehat P_{\theta,a,t,\Delta}.
\]

一个可训练实现为每个原子产生 B 个候选：

\[
\widetilde z_{ir}=F_{\theta,r}(z_i,a,t,\Delta,c),\quad
\widetilde w_{ir}=w_i\pi_{\theta,r}(z_i,a,t,\Delta,c),
\]

\[
\pi_r\ge0,\quad \sum_r\pi_r=1.
\]

动作只能控制当前推进区间。相同 \(\theta\) 用于所有合法阶段、群体和动作；不设独立终点预测头来绕过中态。

B>1 的分支必须由实测条件异质性支持。若 B=1 已足够、支持集从不增长，后续压缩没有独立职责，应直接去掉。

### 4.3 响应保持压缩

给定末端任务 \(q\) 与后续动作序列 \(\sigma\)，后向查询为

\[
v_{\sigma,q}=P_\sigma q.
\]

训练侧构建并冻结 \(\Phi_t=(\hat v_1,\dots,\hat v_M)\)，覆盖多个真实后缀、自然演化及必要当前观测。实际实现用固定小型查询网络计算；不在每次压缩时展开指数数量的未来路线。

压缩为

\[
C_K(\nu)=\sum_{\ell=1}^{L}\alpha_\ell\delta_{\widetilde z_\ell},
\]

\[
\min_{\alpha\ge0,\ \mathbf1^\top\alpha=1,\ \|\alpha\|_0\le K}
\left\|\sum_\ell\alpha_\ell\Phi_t(\widetilde z_\ell)
-\sum_\ell\widetilde w_\ell\Phi_t(\widetilde z_\ell)\right\|_W^2.
\]

输出是原候选支持点的正权重子集，避免为拟合查询制造任意“终点答案坐标”。仍不能排除过拟合，必须用独立 Reader 与未用于压缩的真实查询检验。

同一份状态使用预先确定的多后缀查询菜单压缩，不能因测试时用户选择不同后续动作而改写当前状态。实际部署可缓存该状态，丢弃起点原始输入，再接任一有数据支持的动作。

因此本轮只有一个共享模块：

\[
\boxed{\mathcal T_{\theta,a,t,\Delta}=C_{K,\Phi_t}\circ\widehat P_{\theta,a,t,\Delta}.}
\]

### 4.4 压缩存在性与误差的职责

候选查询向量的仿射维数为 r 时，Carathéodory 原理保证至多 r+1 个候选点可精确保留查询矩。故 K≥r+1 是一般精确保证的充分预算；K<r+1 时不能无条件承诺精确。该定理及正权重求积不是本项目的新理论。

令同一已拟合核的未压缩递推为 \(\mu_{k+1}=\mu_kP_k\)，压缩递推为 \(\hat\mu_{k+1}=C(\hat\mu_kP_k)\)，且初态相同。记

\[
\delta_{k+1}=\hat\mu_{k+1}-\hat\mu_kP_k.
\]

则对末端查询 q，

\[
\langle\hat\mu_T-\mu_T,q\rangle
=
\sum_{k=0}^{T-1}
\langle\delta_{k+1},P_{k+1}\cdots P_{T-1}q\rangle.
\]

因此，应保护的是剩余动作对查询的后向作用。若

\[
P_{k+1:T-1}q=\sum_jc_{kj}\hat v_j+r_k,\qquad
\|r_k\|_\infty\le\eta_k,
\]

且每个查询的单次保留误差≤εk，则

\[
|\langle\hat\mu_T-\mu_T,q\rangle|
\le\sum_k(\|c_k\|_1\varepsilon_k+2\eta_k).
\]

这是相对同一模型的压缩误差界，不是生物预测保证。与真实过程比较还需模型误差。对真实查询 v 与近似查询 \(\hat v\)，若 \(\|v-\hat v\|_\infty\le\eta\)，单次真实查询误差最多 ε+2η；少量数据通常无法认证全域 η。

逐动作查询都保留到 ε，动作差误差≤2ε，群体双差≤4ε。只保留差值不能约束共同偏移。若同时精确保持两个动作值，再加它们的差不会增加信息。

### 4.5 不允许悄悄改变的数学假设

- 固定 per-atom 查询的推导要求核对群体测度线性，或外部 context 固定。若读取压缩后的群体组成反馈改变核，需要额外保留反馈充分量并重新推导。
- 群体比例不等于总量；归一化快照通常无法把状态转换、选择性增殖与死亡分开。
- 有限时距核不自动识别瞬时生成元。特别是 \(z'=z+\Delta v_r\) 且 v 有界时，新增条件方差为 \(O(\Delta^2)\)，不能声称它已经识别连续扩散。
- 隐时间、生成时间和真实小时不能混用。本轮不用人工半步作为真实新样本。
- 只在有限查询菜单上保持一致，不保证任意新行动或非线性群体 Reader。
- 若查询空间严格闭合 \(P_a\Phi=A_a\Phi+b_a\)，直接存 \(m=\mathbb E_\mu\Phi\) 并推进即可；atoms 此时可能冗余。

## 5. 与最近邻方法的区别及原创性风险

[Value-Directed Compression of POMDPs，NIPS 2002](https://papers.nips.cc/paper_files/paper/2002/hash/14ea0d5b0cf49525d1866cb1e95ada5d-Abstract.html)、[Value-Directed Belief State Approximation，UAI 2000](https://www.cs.utoronto.ca/~cebly/Papers/_download_/vda.pdf) 已依据未来价值选择保留哪些相关性；[Sequential Kernel Herding，AISTATS 2015](https://proceedings.mlr.press/v38/lacoste-julien15.html) 已研究序贯粒子求积。因此不能把未来查询压缩或动态重组本身当作首创。

相对仓库的具体差别是：连续联合分布、每段共享核内部反复压缩、多动作真实查询以及相同中态的后缀复用。相对经典方法，仍需给出稀缺真实多段监督下可靠学习查询与转移的实质算法增量，并获得同预算独立性能证据。

建议以“已实测后续响应纠正模型查询误差”的训练侧查询为优先：用交叉拟合的真实未来预测器构造查询，不能只使用当前错误 kernel 自己生成的查询。所有模型获得相同真实监督；交叉拟合不创造独立生物样本。

可主张的最终贡献必须同时包含：

1. 真实数据证明某些联合信息具有后续动作价值，且可由合法前史预测。
2. 响应保持压缩相对一般联合核、通用 coreset、低阶矩和查询向量有独立作用。
3. 同一预测态在多个真实后缀和留出真实任务上继续有效。

缺任一项，都不把它升级为核心创新。

## 6. 可执行训练设计

### 6.1 小型首轮配置

- 优先从 DLA 四个原始同细胞通道开始，不另训 encoder；只用训练侧标度与门控。
- 原子预算 K∈{8,16,32}；分支数 B∈{1,2,4}。DLA 首轮默认 K=8、B=2，K=16 为容量敏感性点；这是运行起点，不是已验证最优配置。
- 通用 RNA 适配时冻结既有 encoder，起始 latent 维度 8 或 16；比较更宽固定表示，防止输入瓶颈。
- 查询数 M 与 K 联动；精确保矩原型要求有效仿射秩 r<K。欠预算时显式记录近似误差。
- 同参数共享的小 MLP/FiLM 预测器先作为性能参照。初轮不添加长历史 Transformer、SDE、FM、额外景观或伪时间。

### 6.2 训练锚与梯度

共享核使用真实群体区间的分布监督及真实后段任务：

\[
L_{\rm real}=
\sum_{(i,j)\ {\rm valid}}D(\hat\mu_j,\mu_j^{obs})
+\lambda\sum_{\sigma,q\ {\rm measured}}\ell(R_q(\hat\mu_{i,\sigma}),y_{\sigma,q}).
\]

D 可采用训练侧定标的多核 MMD；未配对的单细胞不能进入逐细胞 MSE。损失按培养/孔/实验日的合法层级汇总，避免细胞数大的样本压倒其他生物单位。这里的 loss 类型本身不是创新。

DLA 后向查询也必须按群体级标签训练，例如 \(Y_{r,\sigma}\approx\sum_{i\in r}w_iq_\sigma(z_i,c_r)\)。不能把某个群体的未来比例复制给群体内每个细胞，称为细胞命运真值。可先用小型联合特征库加岭回归；原子级函数在少量群体快照下可能不可唯一识别，只能核验其群体预测。每样本可等量抽取 512–1,024 个事件降低开销，但不据此增加生物样本数。训练与中态信息审计可由同一批训练产物并行完成，避免反复停留在纯审计阶段。

训练次序：

1. 同一接口训练低容量、普通非线性共享核与强直达；拟合查询网络时仅用训练侧真实标签并做交叉拟合。
2. 冻结表示、kernel、查询，独立比较每段压缩规则；短的两至三段可保留无压缩参考。
3. 若压缩有真实收益，再让 Transition 适应实际压缩后的输入分布；将模型产生的压缩态加入训练，不再仅使用完整实测状态。
4. 硬 LP 支持选择没有现成的全局连续梯度。参考实现不反传该选择；若需联合优化，必须分别评估固定支持的隐式梯度、交替优化或可微近似，不能把 straight-through 宣称为精确梯度。不同梯度方案不应成为首轮默认创新。

本轮没有安装深度学习框架或执行上述神经训练；只执行了下述 NumPy/SciPy 数学探针。

### 6.3 相同预算对照

| 对照 | 所排除的解释 |
|---|---|
| 共同响应、保持状态、固定生成元、FIR（有对应信号时） | 仅平均响应或简单历史卷积 |
| 原生 Transition | 超出已有 action×state 和非对角混合 |
| 同容量 MLP/FiLM / 小 Transformer | 仅更强函数拟合 |
| 独立 program 边缘、联合 mean+covariance、少量高阶矩 | 联合 atoms 是否必要 |
| 同存储量 dense latent、直接 query-vector / PSR | 更多状态缓存或固定未来答案 |
| 同一个 kernel 的随机、几何、核均值、响应保持压缩 | 独立归因压缩规则 |
| 无压缩 kernel（短段） | 压缩造成的误差与上限 |
| 同信息、同真实区间/标签预算强直达 | 终点容量或监督差异 |

记录状态浮点数/字节、模型参数、实际训练时长、推演时延、查询计算和 LP 开销。只报告 token 数不能证明更快。

DLA 四通道、K=8 时，原子状态有 \(8(4+1)-1=39\) 个自由量；四变量一至三阶全部单项式有 34 个非恒定统计量。因此三阶矩基线应与 39 维 DeepSets 连续状态一道进入主比较，不能只与四维或十五维低容量表示比较。

## 7. 数据和破坏性验证

### DLA：主开发场景

用真实 SAG 切换、D3/D4/D5/D6 与四通道联合观测。已有四象限模型、第五类实验和自然/切换路线是强基线。

破坏联合结构时在同一样本、原 Olig2×Nkx2.2 四象限内置换额外通道，保留旧四态比例与各单通道边缘。分别破坏 Pax6–Sox2、额外通道与门内 Olig/Nkx 依赖。不能混入其他样本、日期或未来时点。测量质量层内置换优先；缺 QC 时明确相关性也可能来自测量共同因素。

两类置换应区分：将 Pax6/Sox2 作为整块换行，可保留它们彼此的联合关系，只破坏与前两通道的对应；分别独立换行则进一步破坏二者联合。测试时单独破坏用于诊断模型依赖，同时保留训练与测试均破坏的对照，排除一般分布外输入失效。若声称高于二阶的增益，还需完整协方差和三阶矩对照；在三变量二值表上可做非负范围内的 parity move，保持一、二维边际并改变三阶，但不能将其说成原连续协方差精确不变。

实测 D4 输入是“后段信息上限”；从 D3 生成 D4 再接真实后缀才是开环 Transition。分别评分，不合并成一个主指标。

### SUM-seq：联合秩信息的开发审计

五程序联合秩有输入依据；适合边缘保持置换、低阶矩和联合查询比较。缺真实刺激前态及公共秩限制使其不能承担严格多段验收。没有库大小/QC 列时，不能声称已消除全部技术相关性。

### 后续扩展

Cuomo/LARRY 等已有自然时间或谱系数据可检验自然演化的信息保持，不能充当真实动作组合。纯 bulk 数据没有逐细胞联合分布，不能伪造 atoms 内部结构来声称识别群体异质性。面向大多数数据集的通用性，首先是接口和监督层级兼容，而非每类数据都能够验证相同的科学结论。

新增独立确认队列尚未锁定。已有反复查看/训练的日期、供体、克隆以及交叉验证折均不重新定义为独立样本。现在可以进行开发性能研究，不能提前声称独立生物泛化。

## 8. 性能验收与停止标准

主指标分别报告：

- 真实后段变化和多步事实预测；
- 真实两后缀分支差；
- 匹配背景群体间的动作双差；
- 本人状态对错换状态的优势；
- 未用于压缩函数集的真实后续任务及独立 Reader；
- 相同状态预算的多步误差和推演开销。

结构内部的 query matching、MMD 或 semigroup 只能作为辅助指标。

所有比较使用相同起点、时间、真实中态观测预算、标签及划分。训练随机性用多个 seed 描述；生物不确定性按真正独立培养/日期/供体估计。DLA 日期数少时给出逐日期值与效应范围，不让大量细胞生成虚假的精密置信区间。

预先用开发侧测量重现性和训练噪声确定有意义效应阈值 ε_min。要求相对普通联合核/压缩的主效应超过 ε_min，同时事实预测不发生超容差退化。正式确认的置信区间只能在独立单位充分时解释；小样本开发通过不等于确认。

去留规则：

- 联合状态不优于旧边缘/四态：停止联合机制扩张。
- 协方差或少数高阶矩同样好：保留确定性小状态。
- joint kernel 改善，但专用压缩不改善：保留联合 Transition，淘汰响应保持 coreset。
- 只重现本模型查询、独立 Reader 无收益：判为自洽压缩。
- 长段终点更好、缓存中态不能接不同后缀：判为终点预测改善。
- 查询菜单外真实任务和多段均改善：才进入端到端优化与独立确认。

## 9. 已运行的数值探针

本轮运行 joint_state_probe.py，固定 seed=20261211，NumPy 2.3.5、SciPy 1.17.0。没有生物训练或外部性能验证。

结果：

- 同边缘、同均值、同协方差的三变量群体，经同一后续动作后，期望读出分别为 +0.9 与 −0.9。任何碰撞状态对等概率两组的该读出最低 MSE 为 0.81。
- 8 个联合微状态按 4 个查询压成最多 5 个带权支持；六段动作序列中，最大查询误差为 3.89×10^-16。
- 同一实验中，直接保存四个确定性矩也达到数值精度。该结果明确反对“atoms 必然更优”。
- 两种保留查询相同的群体，在未覆盖动作下读出为 +1 与 −1。有限菜单不能保证未见动作充分性。
- AB 与 BA 的读出分别为 0.45、0.90。顺序效应存在，但不能只凭不对易就声称生物动作顺序被识别。

这些结果验证了问题和边界，不能作为真实性能增益。可复现命令：

~~~bash
python joint_state_probe.py --output probe_results.json
~~~

## 10. 本轮最终研究判断

优先推进这个联合信息传播假说，以普通共享神经转移和简单统计量为强对照。科学目标是明确哪类联合信息需要在每段状态推进后继续存在，以及如何用有限状态容量保留它。

景观、通量、伪时间、观测更新和行动规划暂作为后续兼容接口。当前唯一主线是“共享转移后形成的状态，是否继续保留真实后续动作所需的信息”。

完成文献和数学设计不意味着创新已经成立；完成上述真实多段、同预算、独立读出实验，才决定是否保留为 LatentWorld 核心模块。

