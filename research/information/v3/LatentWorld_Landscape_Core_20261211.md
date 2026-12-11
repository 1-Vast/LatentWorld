# LatentWorld：细胞命运景观与共享预测隐状态核心研究

日期：2026-12-11（Asia/Shanghai）  
研究基线：research `509bad7a9df5983c1fc007fb6b34f84480513c52`；main `3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f`。

## 研究裁决

**值得将细胞命运景观纳入核心研究，但不应把“隐空间＋势能＋环流＋Action”这个组合直接申报为创新。**本轮保留一个主候选：**在多个真实动作下，同时保留未来命运、演化速度和响应变化的共享预测状态**。景观提供状态与转移的数学语义；第二项“非可逆通量”只作为有独立证据才启用的动力学扩展。

最高价值的科学问题由此变为：**两个当前看起来相同、自然命运概率也相近的状态，是否会在某个真实后续动作下，以不同速度、不同概率或不同方向演化？如果会，隐状态能否保留并推进造成这个差异的信息？**

本报告完成最新仓库证据复核、重点原始文献与数据入口核查、数学推导、候选筛选及九组可运行数学反例。没有重新训练生物模型，没有把文献结论或仓库复算声明当作本轮独立生物复现；没有证据足以宣布通用核心创新已成立。全部候选均附可否定条件。

## 1. 最新实验对景观方案提出的约束

以下数值来自固定 research 版本中的原始报告；部分代码已核对，完整服务器原始预测和权重未在本轮重跑。详细路径与证据等级见 `EVIDENCE_MATRIX.csv`。

| 证据 | 关键结果 | 对新机制的约束 |
|---|---|---|
| readout-identifiability | 冻结 RNA 仿射中态可逆；标准化后起点与中态 ridge 预测最大差约 7.22e−15；Jerber 原生到 ridge 的 MSE 差约 96% 可由共同偏移解释 | 不能把预测失效统称为信息丢失；须区分编码损失、读出偏差和数值敏感性 |
| held-query-allocation | WM989 留出克隆：7D 线性 3.40705、7D 核 3.28697、补回遗漏坐标 3.26692；真实查询7D 3.34940，静态7D 3.30487 | “真实未来选坐标”“补回残差方向”已做，且未稳定胜出；单纯命运概率降维不新 |
| sustained-rna-flow | 更新切点后 change RMSE .14955→.12738；只改善当前估计、冻结终点已达 .12883 | 当前状态估计与未来推进必须分别评分 |
| diffusionot-attribution | SDE 与等边际 ODE 的分布预测相同，条件路径判断平均差40.1个百分点 | 拟合群体边缘分布不能识别真实随机路径、扩散或个体反事实 |
| choice-conditioned-state | CHLA-9 全2033基因起点 regret .06662，8D预测中态 .10225，共同选择 .09930；实测切点同reader .14659 | 此处有技术稳定的动作偏好差，但8D传播尚未承接；真实切点失败不能单独证明切点无信息 |
| clocked-snapshot-branch | EKAR +2h 共享流 .14940，跳过中态增量 .13681，强直达 .08799 | 错换变差不足以验收本人增量；零增量必须同时比较 |
| within-stage-fish / ekar | FISH 加定根秩 .14023→.15637；EKAR定根双差 .21952，零交互 .14182 | 可重复几何/伪时间不等于未来响应价值；不能把定根秩换名为景观坐标重做 |
| fish-probability-kernel | 八态耦合核路线留出 .16432，改用同边际乘积输入 .16421；真实联合结构并非收益来源 | 正生成元、耦合率、同缓存状态跨动作已做，不能当新贡献 |
| aliquot-innovation | 心肌第二培养 D3→D11：开环 .28314，本培养D7重启 .26005，同供体另一培养D7 .28736 | 真实观测有培养特异信息，但简单重启已解释收益 |

`information/REPORT.md` 中二维多步 query-Gram 的负结果来自**接收的外部报告**。配套 `REVIEW.md` 说明未收齐原实现/数组，须与可复算的仓库证据分开。该报告中的查询又主要由拟合模型生成，不能提供新的真实监督。

main 代码已经包括 action×state 调制、非对角混合及从首段起点持续 rollout。其 endpoint Flow 与递推均值状态仍是不同路径，生成条件可读取原始 source slots。新状态若声称独立承担未来预测，必须关闭这类原始输入旁路。新增“rollout、action交互、非对角矩阵”本身不构成创新。

## 2. 文献中真正可迁移的内容

### 2.1 用户提供的方法：核查与限制

| 方法 | 经核实的对象 | 可以借鉴 | 不能直接推出 |
|---|---|---|---|
| MIOFlow，NeurIPS 2022 | GAE保留多尺度 diffusion-geodesic；直接学习向量场与快照运输 | 学习适合演化的几何、限制穿越数据空洞 | 几何距离就是真实转移代价；GAE保持未来干预信息 |
| MuTrans，Nat Commun 2021 | 近稳态、近梯度假设下，细胞随机游走及多尺度粗化；核构造满足 detailed balance | 软状态、稳态区与过渡区的区分 | 静态随机游走步数就是物理时间；能识别药物循环与迟滞 |
| PRESCIENT，Nat Commun 2021 | 势能梯度驱动的SDE；分布训练 | 低容量动力学先验、随机命运分布 | 改动初始表达再推进等价于持续给药的动作算子 |
| PI-SDE，Bioinformatics 2024 | 负势能梯度与 reduced HJ 残差 | 明确约束何种演化规律 | HJ是任意随机细胞系统或动作的通用物理定律 |
| Landscape–Flux，PNAS 2024 | 先由RNA velocity重建场，再分析景观与通量 | 用方向性证据区别密度和驱动力 | 静态表达单独识别环流；其基因扰动模拟已通过真实多段干预 |
| TIGON / DeepRUOT / DiffusionOT | 运输、增长、扩散的不同组合 | 区分群体组成和增长，明确随机过程语义 | 稀疏边缘分布唯一分解漂移、扩散、增长 |

MIOFlow 补充材料指出动能项需要谨慎设定；过强时合成轨迹会变直、失去分叉或坍缩。它的收益不能解释为“生物演化必然沿最短路径”。PI-SDE 原式与代码的漂移是 \(-\nabla\Phi\)，HJ项为 \(\partial_t\Phi-\tfrac12\|\nabla\Phi\|^2\) 的残差。随机轨迹上的 Itô Hessian 项使其不能保证每条路径势能下降。

PNAS 2024 原文讨论明确承认：重建场是汇总细胞的平均近稳态场，不能捕捉随时间变化的动力学，也未考虑增殖与死亡。该范围比“通用多步细胞世界模型”窄。[M1–M5]

### 2.2 2026 年新增近邻：避免高估原创性

**MIOFlow 2.0**（arXiv:2603.22564v2，预印本）已经组合几何自编码、神经SDE、增长/死亡和空间环境条件。因此“把这些模块加在同一隐空间”不能作为本项目独立新意。本轮读了方法、训练目标和部分实验；未确认正式会议版本或独立作者代码发布。[M6]

**Dynamic Landscape Analysis，PLOS Biology 2026**从局部分岔结构构建命运景观，使用真实SAG信号切换检验。增加信号的方案得到预测支持；撤去信号时，即时切换到低信号景观的假设失败，重新拟合撤药后参数才改善。这个不对称现象值得作为历史响应能力的研究锚点，不能把所有动态处理都概括为成功的未见条件预测。[M7]

**Landscape control，Communications Physics 2025**已经在给定GRN动力系统中研究势垒控制；**2026年线虫EGF/Notch脉冲研究**进一步有真实时序干预与命运读出。因此“动作改变景观”本身也有直接先行。可迁移的是可控信号、真实时长与可达命运的联系，不能省略模型识别和实验支持。[M8–M9]

### 2.3 CV / 机器学习迁移：保留机制，不复制架构

**Olaf-World，ICML 2026**关注跨背景 latent action 的语义对齐。其序列变化对齐项包含 \(K^{-1}\sum_i(s_{i+1}-s_i)=(s_K-s_0)/K\)，仅该项约束净位移；完整模型另有有序条件。细胞中同一药物在不同状态产生不同位移可能正是需要保留的机制，不能强制相同位移。从未来RNA反推出的action也不能成为部署输入。[C1]

**Learning Decision-Sufficient Representations for Linear Optimization，COLT 2026**提示低能量方向仍可改变决策，可由失败见证选择必要方向。但精确测量、回归误差、设计条件数及决策margin条件不能直接迁移到少量培养与技术孔。本仓库已经有真实查询选轴和遗漏方向检验；线性增补方向会退化为普通残差回归。[C2]

**Counterfactual World Models，2026年11月预印本**的残差公式使用已观测事实终点；其加性/短时作用通道条件不自动适用于隐藏药敏性与新一段给药。不能用它重新包装已失败的单位增益观测修正。[C3]

## 3. 五个不能混为一谈的数学对象

1. **观测几何**：表达相似性、图距离、PHATE/GAE。回答哪里相近。
2. **密度景观**：\(U_t=-\log p_t\)。描述相对于指定体积测度的占据密度。
3. **动力学景观/准势能**：由漂移、噪声、边界和渐近条件定义，可能表达稳定性与势垒。
4. **预测命运函数**：有限时间、指定动作下到达某命运或实现功能的条件期望。
5. **共享生成元**：决定当前状态怎样随物理时间和动作继续演化。

只有第五项给出了可重复推进的机制；前四项分别约束其状态、方向或读出。将它们命名为同一个“景观”会掩盖可识别性差异。

## 4. 景观—通量的正确公式与反例

对 \(X_t\in\mathbb R^G\)，采用 Itô 约定：

\[
dX_t=b_a(X_t,t)dt+\sqrt{2D_a(X_t,t)}dW_t,
\quad D_a=D_a^\top\succeq0.
\]

令 \(p(x,t)>0\)，则

\[
\partial_t p=-\nabla\cdot J,
\quad J_i=b_i p-\sum_j\partial_j(D_{ij}p).
\]

由乘积求导直接得到

\[
\boxed{b_a=-D_a\nabla U_t+\nabla\cdot D_a+J_t/p_t},
\qquad U_t=-\log p_t.
\]

截图里的简式适用于常扩散；只有稳态、质量守恒及适当边界下才有 \(\nabla\cdot J_{ss}=0\)。瞬态剩余流不必无散；无散也不意味着与 \(\nabla U\) 点态正交。

若绝对质量密度为 \(n\)，净增长率为 \(r\)，则

\[
\partial_t n=-\nabla\cdot J_n+r n.
\]

归一化后 \(p=n/\int n\) 满足

\[
\partial_t p=-\nabla\cdot J_p+(r-\bar r)p.
\]

所以组成稳态仍可能存在 \(\nabla\cdot J_p=(r-\bar r)p\)。高丰度既可能来自驻留，也可能来自增殖、选择或采样。只有相对组成时，\(r\) 与 \(r+c(t)\) 产生相同组成路径，绝对增长不可识别。

### 4.1 同一景观可以对应相反流向

令 \(R=\begin{pmatrix}0&-1\\1&0\end{pmatrix}\)，考虑

\[
dZ=(-I+\omega R)Zdt+\sqrt2dW.
\]

任意 \(\omega\) 都具有 \(N(0,I)\) 稳态，因为协方差方程
\(AC+CA^\top+2I=0\) 在 \(C=I\) 时恒成立。但 \(\omega\) 控制循环方向；从相同非稳态起点出发的未来不同。已执行的数值例子：\(\omega=\pm1.5,t=.8,z_0=(1,0)\)，第二坐标的未来均值相差 **0.837584**，稳态协方差完全相同。

### 4.2 顺序效应不证明必须有通量

两个动作都可为纯梯度场：\(b_a=-H_az,b_b=-H_bz\)，其中 \(H_a,H_b\) 对称正定。但

\[
e^{-hH_b}e^{-hH_a}-e^{-hH_a}e^{-hH_b}
=h^2(H_bH_a-H_aH_b)+O(h^3).
\]

对称矩阵未必交换。数值例子的两种顺序终点距离为 **0.076168**。因此，AB与BA不同只能支持顺序依赖，不能单独归因于固定动作下的环流。

### 4.3 密度谷底还依赖隐坐标

对可逆编码 \(z=E(x)\)，

\[
U_z(E(x))=U_x(x)+\log|\det DE(x)|.
\]

例如 \(X\sim N(0,1), Z=e^X\)。X密度峰在0，映射到Z=1；Z密度峰却在 \(e^{-1}\)。所以任意隐空间的密度峰不自动是坐标无关的生物吸引子。非可逆编码还有隐藏变量记忆，问题更强。

### 4.4 现成的势能＋反对称结构不是新发明

\[
b=-(D+Q)\nabla V+\nabla\cdot(D+Q),\qquad Q^\top=-Q
\]

在适当条件下保持 \(\pi\propto e^{-V}\)。这是 NeurIPS 2015 的既有构造，保证不变分布而非真实生物演化。它可作为受约束基线，不能作为本项目创新声明。[T1]

## 5. 主候选：多动作下可继续推进的命运坐标

### 5.1 状态与信息接口

合法历史为 \(H_t=(O_{\le t},a_{<t},t_{\le t},c)\)。c为部署时可获得的供体/环境等背景，不允许包含未来路线标签、未来回收是否成功、尚未实现的治疗时长。

群体状态可采用

\[
S_t=(\nu_t,m_t,c_t),\quad
\nu_t=\sum_i w_i\delta_{z_i},\quad z_i=\phi(O_{t,i}).
\]

\(\nu_t\) 表示群体内异质性；\(m_t\) 仅保留经独立证据确认必要的历史统计，初始候选可为空。对S的观测不确定性应另外表示，不能与群体内细胞差异或参数不确定性混同。若已有连续群体向量足以满足查询，不强制使用粒子或概率单纯形。

一个真实未来查询 q 包含后续动作序列 \(\sigma\)、真实时距 \(\tau\) 和功能/命运读出 f：

\[
r_q(H_t)=\mathbb E[f(O_{t+\tau})\mid H_t,\operatorname{do}(\sigma)].
\]

只有实验分配/混杂控制支持时才能使用 do 语义。否则称条件预测。状态充分性相对于已支持查询族定义：存在 \(R_q\) 使 \(r_q(H_t)=R_q(S_t)\)。有限查询验证不能推广到任意未知动作。

### 5.2 为什么只用命运概率仍不够

固定动作的 committor

\[
q_a(x)=P_x^a(\tau_B<\tau_A),\qquad \mathcal L_aq_a=0
\]

表达先到B的概率。将生成元改成 \(k\mathcal L_a\) 不改变q，却改变到达时间。区间[0,1]内布朗运动的q=x；\(D=1\) 与4时，x=.5的平均吸收到达时间分别为.125与.03125。

此外自然动作下相同q并不保证干预后相同响应。因此状态必须保护**有限时距命运、作用速度和动作敏感性**，不能只缓存某个终点概率。[T2–T3]

### 5.3 新研究的数学门槛：受控随机闭合

设微观生成元

\[
\mathcal L_af=b_a\cdot\nabla f+D_a:\nabla^2f.
\]

编码 \(z=\phi(x)\in\mathbb R^d\) 后，Itô公式给出

\[
B_{a,i}(x)=\mathcal L_a\phi_i(x),\qquad
G_{a,ij}(x)=\nabla\phi_i^\top D_a\nabla\phi_j.
\]

一个清晰的充分条件是：所有允许动作下，B和G在每条 \(\phi^{-1}(z)\) 纤维上相同，故只依赖z；再加必要正则性和过程唯一性，得到闭合隐扩散。这是数学充分条件，不声称现有快照能验证它。

对任务函数q，定义半归一化 carré-du-champ

\[
\Gamma_a(q_i,q_j)=\tfrac12[\mathcal L_a(q_iq_j)-q_i\mathcal L_aq_j-q_j\mathcal L_aq_i]
=\nabla q_i^\top D_a\nabla q_j.
\]

**主候选的新增假设**：压缩应同时保持真实后缀函数、其动作条件变化与有数据支持的条件变异。仅保存自然命运/当前几何或平均未来值，可能漏掉干预敏感性；仅匹配条件均值，又可能漏掉影响阈值命运的条件方差。

这与已有“固定真实查询选轴”的实质差异应落实为**估计并检验动作变化与随机闭合的算法**，而非增加一个监督头。生成元、committor、Γ与粗粒化本身均为既有数学；原创性必须来自新估计方法及独立真实续接收益。

### 5.4 可执行的最小学习方案

冻结静态Encoder，优先使用低容量状态映射和共享转移。对已支持的动作/时距，拟合群体状态算子 \(S_{t+\Delta}^-=\mathcal T_{a,\Delta}(S_t^+)\)；只有时间分辨率和身份对应足够时再拟合连续生成元。若采用细胞粒子表示，微观核 \(K_{a,\Delta}(z,dz';m,c)\) 推进 \(\nu\)，同时更新必要的m与c；K和完整群体算子T不是同一个数学层级。

对真实配对的短时状态变化，可以估计

\[
\mathbb E[\Delta Z\mid H_t^{\rm cell},a]/\Delta\approx B_a(z,m,c),
\quad\operatorname{Cov}(\Delta Z\mid H_t^{\rm cell},a)/(2\Delta)\approx G_a(z,m,c).
\]

本处Z指身份连接的细胞潜坐标，右侧须仅依赖合法压缩信息；这与完整群体S的后验不确定性不同。观测编码 \(\phi(O)\) 也不默认等于无测量误差的 \(\phi(X)\)。技术噪声、时间相关观测误差和有限时距偏差必须校准；不能把不同时间测到的不同细胞任意配对代入，也不把抽样均值的方差当细胞过程扩散。对未配对RNA群体，只使用同培养的有限时距群体查询与分布监督，不伪造上述条件矩。

训练目标采用真实标签的

\[
\mathcal L_{\rm pred}=
\sum_{(g,\sigma,\tau,f)\in D_{\rm train}}
\ell\big(R_f(\mathcal T_\sigma(S_{g,t})),Y_{g,\sigma,\tau,f}\big),
\]

并在支持配对时添加校准的条件矩误差。这里g为真实生物单位，\(\mathcal T_\sigma\) 是同一核心转移按动作顺序的组合。缺失分支使用mask，不补造伪真值。Reader与目标选择必须在训练侧固定；未见查询的Reader只能用允许的训练任务数据拟合。

进一步使用合法历史作为残差诊断工具：若在给定S、a后，历史仍能重复预测真实后缀残差，当前状态不足。只有定位到编码缺口才扩展最小坐标；若只是共同偏移或读出正则不同，修正Reader。新增坐标还必须从更早前缀被推进，才能成为预测中态的一部分。

从未观测到的随机创新不可能被开环提前恢复。其应进入预测分布，待观测更新修正，不能用强制中态对齐迫使模型拟合不可预测噪声。

### 5.5 将候选落实为有限数据上的受控闭包修复

为避免只重复“未来监督选轴”，最小原型还须检验**查询在合法动作前缀下是否仍可由同一状态表达**。对固定后缀σ的真实未来查询r_σ，令P_(a,Δ)表示已识别条件下、施加动作a并经过Δ时间后对新历史取条件期望的算子，则迭代期望给出

\[
P_{a,\Delta}r_\sigma(H_t)=r_{(a,\Delta)\circ\sigma}(H_t).
\]

这不是一个新的定理；它是预测状态/后向算子的已有结构。新的候选算法职责应落在：从真实前缀—切点—后缀样本中发现该表达在哪里失败，分清读出缺陷、状态缺失与不可预测创新，并只修复可以由较早状态继续推进的最小信息。

一个可实施的四步程序为：

1. 在训练内部发现集上，用真实后缀标签定位同状态近邻中稳定不同的响应；由独立训练单位复核，排除测量噪声和共同偏移。没有显著差异不等于足够相同，压缩需结合预设等价区间。
2. 固定充分宽状态与校准Reader诊断：若宽状态也不能解释差异，不启动状态扩展；若原状态可由更合适Reader解释，先修Reader；只有可靠编码缺口才学习一个候选坐标。
3. 把这个坐标放入与原状态相同的递推接口，要求更早前缀产生的预测切点能接至少两个真实支持后缀。用同信息、同最终维数的普通监督降维/残差回归作对照；禁止终端Reader读取更早原始观测。
4. 新坐标既须改善独立后缀，也不能破坏已有查询。自适应发现用过的集合立即标为开发，整个扩展程序在未参与选择的生物单位上确认。

训练中可用多个真实前缀/后缀的监督残差衡量闭包缺口，不允许用模型生成的未来彼此对齐充当真实证据。仅有单区间数据时，该程序只能检验该区间；多步能力不能凭合成前缀补足。对有身份连接的动态观测，再进一步检验第5.3节B、G条件；群体快照版本只主张有限查询的预测闭包。

如果最后实现等价于固定query-Gram、降秩回归或已有的一次残差补轴，则应判定原创性不足。真正需要检验的是这个**发现—定位—最小修复—再次推进**过程是否比固定表示，在较少真实序列监督下获得稳定的多动作复用能力。这仍是未验证的算法候选。

### 5.6 景观几何的实际职责

可把多个真实查询的敏感方向形成局部预测度量：

\[
G_{\rm task}(z)=\sum_{q\in\mathcal Q}w_qJ_{R_q}(z)^\top W_qJ_{R_q}(z)+\epsilon I.
\]

该量衡量压缩/数值误差对未来任务的影响，**不是生物势能或真实运输代价**。它不应由一个拟合模型自产大量查询来获得虚假的覆盖；需真实训练后缀、训练内交叉拟合和独立验证。它只能是状态学习的辅助对象，单独使用仍可能退化为监督降维。

对于线性状态与Reader，\(\min_{W,C}\|Y-XWC\|^2\) 就是 reduced-rank regression；残差增补方向也只是正则回归。仅有这种收益不满足高创新标准。

## 6. 条件候选：任务可识别的非可逆通量

**该候选不默认开启。**须先在固定动作下，用真实时间连接观测证明可逆解释不足，再问通量是否改善未来续接。

近稳态、适当观测与采样条件下，可检验

\[
A_a(\tau)=\mathbb E[Z_tZ_{t+\tau}^\top-Z_{t+\tau}Z_t^\top\mid a].
\]

平稳、时间可逆且所用观测在时间反演下为偶变量时A为零；非零可否定该解释。零并不能证明可逆，因为所用坐标和二阶统计可能看不见环流。非平稳、增长选择、时间错位、仪器漂移都可能制造非零值。单个标量报告器自身的1×1反对称量恒零；任意延迟嵌入也不能自动解释为物理流。

最小模型组：无结构低容量共享场、明确零稳态流的可逆基线 \(b=-D\nabla V+\nabla\cdot D\)、使用相同D约定的最小Q扩展。若使用普通纯梯度 \(-\nabla V\)，须同时固定常数标量扩散才能将它直接当作该可逆参照；一般D下纯梯度漂移未必可逆。D、V、Q不同时大规模自由化；固定相同数据、容量与调参预算。用真实后续功能误差、动作差及独立时间泛化评价，不能用训练密度或漂亮环流图。只有非平稳资料时可以比较这些预测结构，但不据此宣称识别稳态环流。

若多个初始群体在同动作下有时间连接，可估计其对共享参数的辨识性。令实测查询向量为 \(m(\theta)\)，\(J_{\rm obs}=\partial m/\partial\theta\)。奇异值接近零的参数方向在当前实验下不可稳定识别；不能给它们生物解释。可以保留低容量规范选择，但须报告那是归纳偏置。新增动作/测量应优先增加任务相关可辨识方向。

**创新声明的最低门槛**不是“加了Q”，而是：识别出旧状态未保存的真实非可逆信息，以更少监督稳定推进它，并在独立后续动作上产生可归因收益。若纯梯度已足够或Q只提高训练拟合，删除Q。

## 7. 统一 Transition、Flow、观测更新和下游任务

统一的是状态接口与预测职责，不必强行令每个模块共享同一速度网络。

\[
S_{t+\Delta}^-=T(S_t^+,a,\Delta),\quad
S_{t+\Delta}^+=U(S_{t+\Delta}^-,O_{t+\Delta}),\quad
\widehat Y_q=R_q(S).
\]

观测估计与演化分开：U接收新测量；T仅接收合法状态、动作、真实时长。无观测时U为恒等；最强简参照包括不更新、完整实测重启与训练侧校准增益。心肌证据支持真实培养状态更新，未证明复杂滤波必要；CHLA单位增益失败也不否定全部观测更新。

若Flow用于生成给定预测状态的细胞分布，应条件于同一S，不能通过原始起点或未来标签旁路。若Flow本身实现状态转移核，其生成的完整状态必须供下一段复用。生成内部时间 \(u\in[0,1]\) 不等于物理时长 \(\Delta\)。

\(\mathbb E[T(Z)]\neq T(\mathbb E Z)\) 一般成立。例如中态为等概率±1，下一段是平方，真实均值为1，而平均状态推进为0。因此保留转移均值是否足够由未来查询决定，不能把增加噪声样本误认为已经完成概率状态闭合。

四阶段训练围绕同一状态组织：静态表示；有真实未来的状态适配；共享转移及预测中态续接；观测更新和独立Reader/生成接口验证。部分解冻仅在前面机制有效后做正交对照；不把联合训练技巧替代核心贡献。

## 8. Action设计与反事实推理的合法范围

动作描述包括已知干预对象、剂量、给药/撤药、计划持续时长和次序。实际达到某恢复阈值才结束的周期时长，是一个结果或停止时间；在周期开始时输入它会泄漏未来。历史累积暴露只有在观测时已发生才合法。

对可微受控生成元，某动作对未来命运查询的局部作用为

\[
(\mathcal L_a-\mathcal L_0)q
=(b_a-b_0)^\top\nabla q+(D_a-D_0):\nabla^2q.
\]

这给出了“动作改变什么”的预测语义。它不要求动作产生统一位移，也不等于朝密度谷底移动。有限时间规划仍须积分整个真实动作程式；局部梯度不是长程最优方案。

已有真实动作菜单内可比较多目标效用及regret；面积、总量、耐药组成等目标冲突时，报告Pareto关系，不隐藏为一个任意加权分数。对尚未识别的动作，宜优化兼容模型集合下的稳健效用或设计能区分模型的测量，不把任意latent插值当可执行实验。

应明确区分条件预测、干预均值和同一个体反事实。设 \(U\sim Bernoulli(1/2)\)：机制I为 \((Y^0,Y^1)=(U,U)\)，机制II为 \((U,1-U)\)。两臂边缘完全相同，但给定 \(Y^0=0\) 时反事实 \(Y^1\) 分别为0和1。共享Flow噪声只选定一种跨世界耦合，不能验证它真实存在。

因此，本项目优先验收真实姐妹培养/分支上的条件平均响应与历史×后续动作交互；个体反事实只能在明确结构假设和配对支持下进一步讨论。

## 9. 本轮已经执行的数学检验

运行环境：Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0；完整源码 `math_probe.py`、结果 `math_results.json`、图 `landscape_probes.png/svg`。

| 构造检验 | 数值结果 | 排除的错误推断 |
|---|---|---|
| 相反OU环流，共同稳态 | 稳态协方差差0；同一起点未来第二坐标差.837584 | 同一景观识别同一动力学 |
| 两个纯梯度动作交换 | 终点差.076168 | 顺序效应必需环流 |
| 自然动作闭合、干预不闭合 | 相同z的自然漂移均0，干预漂移+1/−1 | 自然状态可直接迁移所有动作 |
| 同均值不同扩散 | 阈值事件概率.317311/.617075 | 均值闭合足以预测全部命运 |
| 同committor不同速度 | 命运概率均.5，到达时间.125/.03125 | 命运概率给出时间尺度 |
| 漏掉div D | 错误稳态流/密度最大值4；修正后8.9e−16 | 状态依赖扩散可套常数D简式 |
| 3状态环流与对偶读出 | 稳态查询差0，指定初始状态的查询差.142424 | 边缘匹配即可识别通量；代数对偶即预测有效 |
| 相对增长与反事实 | 组成差1.1e−16，总量比4.953；相同边缘兼容相反反事实 | 相对组成识别绝对增长；生成耦合即个体真值 |
| 平均查询能量压缩 | 相对MSE约2e−6，动作选择错误率.5 | 小平均误差保证动作选择；残差选轴天然新颖 |

这些是解析反例与数值核查，不是生物数据训练。它们用于淘汰不成立的论证，不用于宣称候选已有效。

## 10. 数学与生物学先验应如何进入核心

| 先验 | 实际职责 | 允许强度与失效条件 |
|---|---|---|
| 概率非负、归一化、合法时间顺序 | 状态与计算接口合法 | 可硬约束；绝对质量应另用数量/生长证据 |
| 已知命运标记、功能终点 | 给查询明确生物含义 | 使用训练侧确定的门控和独立读出；不能由同一模型自定义命运再自证 |
| RNA velocity / 代谢标记方向 | 局部短时方向的辅助观测 | 误差加权软约束；剪接模型、投影及时间尺度未验证时不当长程真值 |
| 数据流形邻域 | 避免无支持区域的任意插值 | 作为可移除正则；真实动作可能离开静态训练流形 |
| 已知药物靶点/通路 | 约束哪些生物变量可能被动作直接调制 | 不能硬设所有状态同方向；有脱靶、剂量和适应条件 |
| 稀疏GRN或program耦合 | 在可解释原坐标/明确映射下限制自由度 | 任意旋转隐空间的正负边不直接是激活/抑制；从预测Jacobian推因果需额外证据 |
| 细胞周期/反馈/承诺 | 提醒模型允许循环、迟滞和持续响应 | 不等于每数据都需环流或记忆；用真实时间与撤药后响应选择 |
| 势能梯度、最小动能、HJ、全局收缩 | 限制候选动力学类 | 均须单独消融；不能当所有细胞系统的定律 |

伪时间只作为固定局部条件下的可移除几何辅助。若设置 \(d\tau/dt=\alpha(S,a)>0\)、\(dS/d\tau=F(S,a)\)，实际观测只约束乘积 \(dS/dt=\alpha F\)。没有物理时间与额外规范，速度和潜在时钟不能分别识别；动作切换或循环也不必存在全局单调进程标量。

多步稳定性应按未来任务判断。令

\[
d_{\mathcal Q}(S,S')=\sup_{q\in\mathcal Q}|R_q(S)-R_q(S')|.
\]

这通常只是伪度量。若在支持域内每步转移在该量下具有Lipschitz常数 \(L_k\)，局部误差为 \(\epsilon_k\)，则

\[
e_n\le\Big(\prod_{k=1}^nL_k\Big)e_0+
\sum_{j=1}^n\Big(\prod_{k=j+1}^nL_k\Big)\epsilon_j.
\]

其条件必须包含后续查询所需的区分能力；有限任务检查不保证全部未知任务。强制所有 \(L_k<1\) 虽可限制误差，却可能删掉真实药敏性放大和命运分岔。应控制无任务价值方向的数值误差，保留经数据支持的响应放大。

## 11. 去留决定

**优先保留一条主线：多动作下可继续推进的预测命运状态。**通过真实有限时距与后缀检验，确定状态需保留哪些命运、速度和响应信息；明确第一、第二条件矩在不同数据上的可检验范围。

**仅条件保留通量扩展。**先证明固定动作下有可观测的非可逆信息，再证明最小通量成分对独立预测必要。势能、图几何、伪时间、Flow、观测更新与行动设计均服务同一状态，不能拆成五个创新点。

若主候选只能获得普通监督降维、Reader校准或更大容量的收益，就终止其核心创新声明。若新数据仍不支持真实中态对后续响应的价值，应优先定位数据身份、读出和覆盖，不继续扩大转移。

文献身份、官方实现、读取边界见 `SOURCES.md`；数据支持与逐项可证伪实验见 `PROTOCOL.md`。


---

# 附录 A：实验与数据协议

# 最小判别实验与数据准入协议

状态：设计已冻结为可评审草案；尚未执行生物训练。与 REPORT.md 的一主一条件候选配套。

## 1. 核心问题与结果解释

主假设 H1：当前几何或自然命运概率不足以承接真实后续动作；一部分合法历史/观测信息改变动作条件变化方向或速度。学习保留这些信息的状态，可以在同一个共享转移中持续使用。

替代解释：

- H0a：当前状态含有所需信息，只是Reader未校准、正则化几何错误或保存精度不够。
- H0b：新增状态仅改善当前量的估计，没有改善未来量。
- H0c：收益来自额外输入、标签、容量、调参预算或输出共同偏移。
- H0d：终点任务得到改善，中态不承担后续职责。
- H0e：新增坐标由观测创新决定，无法从更早状态开环预测。
- H0f：所谓历史差由培养环境、残留给药、选择性增殖/死亡或测量偏差造成。

条件假设 H2：固定动作下存在能被观测并重复、且对未来预测有用的非可逆信息；最小通量扩展能胜过同预算梯度模型与无结构动力学。AB/BA不同不是H2的充分证据。

## 2. 数据准入层级

| 真实支持 | 允许研究 | 不允许升级成 |
|---|---|---|
| 静态表达图谱 | Encoder、观测分布、几何辅助、任务迁移覆盖 | 生物时间、动作响应或通量识别 |
| 多时点独立细胞快照、共同培养标识 | 群体边缘演化、有限时距查询、采样不确定性 | 逐细胞条件转移、二次变差、真实细胞路径 |
| barcode/谱系连接 | 与可核验祖先/克隆关联的后代分布 | 同一个体两种动作潜在结局；克隆数等于独立培养数 |
| 活细胞身份连续追踪 | 给定已观测历史的条件动态、时距与增量 | 自动可识别的全转录组动力学或动作因果效应 |
| 同前史真实后续分支 | 分支均值/分布差、群体特异响应、支持菜单内选择 | 缺失分支或个体反事实真值 |
| 多前史、同后缀 | 历史传播与历史×动作作用 | 若只一个后缀，完整factorial交互 |
| 实测绝对细胞数/增殖死亡读出 | 总量及相对组成的分离 | 用测序回收数替代绝对活细胞数 |

所有矩阵/图/归一化/Encoder适配/标签选择在训练数据拟合。既有公开图谱预训练与评估队列按供体、细胞系、实验批次和原论文accession检查重叠。历史反复使用的测试队列记录为开发/复核。

## 3. 优先数据：动态信号命运实验

### 3.1 DLA / 神经发育（优先新外部候选）

原文：https://doi.org/10.1371/journal.pbio.3003953  
流式数据：https://crick.figshare.com/projects/Neural_Tube_Decision_Landscape/250460  
代码：https://github.com/MarineAFontaine/Dynamic-Landscape-Analysis-DLA-  
原归档：https://doi.org/10.5281/zenodo.15584010  
已发表RNA：GSE236520、GSE255338。

原文提供SAG恒定条件及真实升降信号、时间点和命运组成。特别有判别力的是升信号预测成功，而撤药后即时换景观失败、事后refit才改善。**预定比较**：当前信号驱动的模型、已发生暴露历史、实测切点状态、预测切点状态，以及这些信息的匹配直达对照。

主要任务按培养/实验series构建真正的观测和动作图。先核对流式文件的replicate、切换、样本时间和marker门控；从论文平均比例重建的序列不能替代真实单位。作者的群体快照不提供逐细胞轨迹，不能用来估计条件二次变差。RNA与流式不自动配成同一培养、同一细胞。

开发阶段只在训练单位决定状态维数、历史统计和动力学参数化；独立series和至少一种完整切换程式留出。若只有少数series，报告单位级结果和宽区间，不靠细胞数提高名义n。项目外部资源不自动等于未受选择的独立确认：需核对既有档案和预训练语料。

生物解释也须保守：撤药后的持续响应可以来自充分细胞状态中的内部承诺、未测调控、残留作用或群体选择。当前信号模型失败不等价于必须添加一个永久记忆标量。

### 3.2 IRIS信号历史与阶段性扰动（条件候选）

原文：https://doi.org/10.1038/s41592-026-03213-8 ，Nature Methods 2026，Reconstructing signaling histories of single cells via perturbation screens and transfer learning。官方代码：https://github.com/Pulin-Li-Lab/IRIS-signaling-inference 。本轮原文检索核实：hM_d4对应GSE289836，hM_d7与hE_d8另见GSE327767。因此不能再将全部数据归入GSE289836，也不能沿用后两阶段原始数据尚未公开的旧结论。

可用价值是已知信号通路组合、阶段和真实处理窗口，可检查相同当前观测下历史信号是否仍具有未来预测价值。既有仓库对hM_d4的整理支持真实顺序组合条件，但其barcode标识的是处理条件，不是谱系身份；不能连接成逐细胞轨迹。身份准入尚未完成：必须从sample sheet确认每个前缀—切点—后缀是否来自可追溯培养，哪些是独立重复，哪些只有筛选标签或终点参考。GEO中的library数量不能当独立生物重复。由终点表达反推的历史标签不能作为“已知真实历史”回填世界模型，也不把迁移学习推断结果当后续真实动作标签。本轮不将IRIS计入已准备完成的多步训练集。原文的信号标签推断划分不能直接继承为未来预测评估，应按实际条件、完整动作历史和独立生物单位重新划分。

### 3.3 2026线虫EGF/Notch脉冲（条件候选）

原文：https://doi.org/10.1073/pnas.2521973123 。有温敏等位基因、时间脉冲与真实命运读出；适合行动程式和有限时距命运预测。不是高维RNA多步轨迹。本轮核实出版身份和公开摘要，全文/原始单位级数据准入尚未完成，不计为可立即训练队列。

## 4. 既有面板的具体职责

| 面板 | 本轮可复用职责 | 限制与停止点 |
|---|---|---|
| WM989 FISH | 多培养实测切点、真实换药分支；低容量共享后缀与状态替换 | 仅固定区间；缺V→V；已曝光；不能估计内部连续流或个体反事实 |
| WM989 RNA→gDNA | 多前史真实后缀、跨测量功能读出；有限时距命运/相对响应 | 一个母培养；条码不是新培养；相对丰度不是绝对生存；既有查询选维已阴性 |
| CHLA-9 | 两药偏好反转及压缩/读出/推进归因 | 七谱系同亲本、三技术读数；旧药对选择；缺新assay-day确认 |
| EKAR活细胞 | 真实时间、局部方向、观测历史与后续功能接口 | 少物理孔、仅三日；分叉前已有双差；单报告器不能直接确定多维通量 |
| 心肌19供体 | 本培养与同供体另一培养的观测更新 | 自然演化，无动作分支；主时窗正、反向时窗不稳定 |
| Jerber / Cuomo | 快照自然演化、读出校准、时间跨度 | 不提供逐细胞动作轨迹；先修共同偏移和源数据身份 |
| 球体系统 | 绝对/相对读出、多目标效用权衡 | 现有技术孔未支持稳健个体化选择反转 |

Cuomo源文献身份需修正：与2020年iPSC分化时序直接对应的是DOI `10.1038/s41467-020-14457-z`，原始公开记录见 https://zenodo.org/records/3625024 。仓库一处使用的 `10.1038/s41467-020-17261-8` 在本轮未能核实为该论文；这不直接证明已用数组错误，但不能沿用未经核实的DOI作为数据身份。

### CHLA时长材料的直接审计

作者仓库固定文件：
https://github.com/kxlinr/ews-signatures/blob/cf3339178d4cae794a6603638d886bdce3169915/Data/tx_cycle_lengths.xlsx

本轮通过GitHub base64读取并在内存解析，blob SHA：`8f119be7585074430b4274191421329b2e5df260`。VDC3行R1–R7记录为13、28、35、24、23、23、23天；另有后期疗程原始表与“for graphing”表不同数值。故“完全没有时间数据”不准确，也不能把这些数字立即当RNA两访次的固定时间差。

必须核对：周期起止、RNA采样相位、汇合/恢复停止规则、图表派生值含义。若结束时长由治疗后恢复达到阈值决定，必须作为停止时间/结果建模，不得在治疗前当已知协变量。

## 5. 最小模型组：先独立，不全融合

### 表示组

R0：冻结原生状态。  
R1：同维普通监督/降秩回归状态。  
R2：同维纯命运/功能查询状态。  
R3：新增实际动作条件变化信息的候选；在配对数据支持时增加条件变异监督。  
R4：同信息充分宽状态，用于判断压缩瓶颈。

固定后续转移与Reader预算后比较R0–R4。候选若增加维数，必须补同最终维数的R0/R1/PCA/随机增补对照。真实目标和训练标签预算完全相同。

### 转移组

T0：保持状态/共同响应。  
T1：固定低容量生成元或同容量有限时距核。  
T2：原生共享Transition。  
T3：低容量可逆景观，固定扩散约定，漂移为 \(-D\nabla V+\nabla\cdot D\)。  
T4：相同D约定下加最小非可逆项；仅H2准入后。  
T5：同容量无结构场。  
D：同信息同监督的强直接预测器，读取相同合法历史、已知动作序列与时长。

不要直接做完整R×T大网格。先R0/R1/R3接T1与D定位状态问题；证实共享续接增益后才比较T3/T4/T5。端点监督与FM为正交对照，不预设FM有效。单实测时距下若generator与direct代数等价，明确标记，不计为动力学独立比较。

## 6. 预测中态的必需破坏性检验

同一预测起点、同一已知前缀生成一次S_cut，缓存后接至少两种真实支持后缀。后缀只传入Transition；终端Reader不读取原始起点、未来标签或另一条隐式直达路径。

同时比较：本人预测增量、零增量、训练共同增量、匹配背景下错换增量、保留历史、擦除历史、实测切点重启、本人实测创新、同供体另一培养创新。仅“错换变差”不够，本人增量须优于零增量。另保存预测分布与均值，检验只推进均值是否改变后续非线性读出。

完整RNA/功能未来指标与当前切点估计分别报告；change=未来−切点时两项必须拆开，必要时用互斥观测估计切点，避免更准减数制造动力学收益。

## 7. 指标、统计与成功标准

主指标事先固定为真实后缀功能误差或分支差；命运概率用Brier/log score与校准，连续读出用单位平衡RMSE。辅助指标包括不同前史下相同后缀差、完整factorial存在时的双差、实际动作regret、长期方向、时间泛化及分布适配。没有完整四格就不报告完整双差。

生物单位为培养、供体、assay-day/批次或实验动物，以真实设计为准。细胞、技术孔、交叉验证折、随机种子都不增加独立生物n。多seed衡量优化方差；置信区间按独立生物单位成组计算。极少单位同时展示全部单位结果，不用窄正态区间掩盖不确定性。

成功必须同时满足：

1. 超过在开发数据预定的最小实际效应阈值δ，并在独立单位上方向稳定。
2. 优于同信息强direct或在监督效率/迁移上有独立、预定优势。
3. 本人预测中态优于零增量及错换；至少两个合法后缀可从同一缓存状态继续使用。
4. 独立Reader仍能检测增益，且不是仅共同偏移或当前估计改进。
5. 删除候选功能后对应职责失效；加入同维普通状态或同容量无结构场不能完全解释收益。

停止规则：若R3没有可靠新信息，停止扩大转移；若实测切点亦无增益，检查读出、测量可靠性和数据覆盖；若Q无固定动作下可辨识作用或不改善独立预测，关闭Q；若效果只在已曝光面板/单目标出现，不升级通用核心结论。

## 8. 时间、方向与分布不确定性的额外检查

将物理时间、培养年龄、给药持续时间、撤药恢复时间分开登记；不能因它们在当前设计中共线就分别赋予因果系数。单区间拟合不能验证任意时间半群。

只要真实动作依赖时间，严格组合应写成非自治 \(T_{t_0,t_2}=T_{t_1,t_2}\circ T_{t_0,t_1}\)，不能盲目要求同一自治半群。代数组合误差与真实中间时间预测分别评价。

参数不确定性、观测噪声、群体异质性、过程噪声和分布外不确定性分别记录。模型ensemble仅是近似不确定性集合，不能宣称覆盖所有可能机制。

## 9. 可复现记录

每条数据边至少保存：dataset/accession/version、真实unit、parent/culture/lineage、split、t_start/t_end、时间定义、action与计划/实现时长、观测ID、可用信息截止、future query、outcome来源、replicate类型、曝光状态、文件SHA256。

每次运行保存：固定训练配置、种子、代码commit、环境、拟合预处理、状态缓存、预测、Reader权重、完整单位级指标、丢弃样本原因与逐项证据决定。任何自适应坐标选择触及的集合立即记录为开发，不继续称独立测试。


---

# 附录 B：文献身份与读取边界

# 文献与证据来源审计

检索日期：2026-12-11。代码入口核实不意味着训练复现；arXiv DOI不冒充正式会议/期刊DOI。

## 景观、几何与动态模型

| ID | 原始论文与身份 | 原文与DOI | 官方实现及本轮读取范围 |
|---|---|---|---|
| M1 | Huguet et al. Manifold Interpolating Optimal-Transport Flows for Trajectory Inference. NeurIPS2022 | [10.52202/068431-2154](https://doi.org/10.52202/068431-2154)；[官方论文](https://papers.neurips.cc/paper_files/paper/2022/hash/bfc03f077688d8885c0a9389d77616d0-Abstract-Conference.html) | [MIOFlow](https://github.com/KrishnaswamyLab/MIOFlow)。读正文与补充、GAE、local/global、能量/密度消融；未运行 |
| M2 | Dissecting transition cells from single-cell transcriptome data through multiscale stochastic dynamics. Nature Communications2021 | [10.1038/s41467-021-25548-w](https://www.nature.com/articles/s41467-021-25548-w) | [MuTrans](https://github.com/cliffzhou92/MuTrans-release)。团队读平衡假设、粗化及J_obj/Comput_Phat代码；未复现 |
| M3 | Generative modeling of single-cell time series with PRESCIENT enables prediction of cell trajectories with interventions. Nature Communications2021 | [10.1038/s41467-021-23518-w](https://doi.org/10.1038/s41467-021-23518-w)；[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8163769/) | [prescient](https://github.com/gifford-lab/prescient)。团队读方法/扰动语义与drift；根线程PMC回读被拦；未运行 |
| M4 | Jiang, Wan. A physics-informed neural SDE network for learning cellular dynamics from time-series scRNA-seq data. Bioinformatics2024 | [10.1093/bioinformatics/btae400](https://academic.oup.com/bioinformatics/article/40/Supplement_2/ii120/7749082) | [PI-SDE](https://github.com/QiJiang-QJ/PI-SDE)，版本c61b3220f4df85957585561bd6b22a92c43cdc3f。核查负梯度、HJ原式、src/model.py与评估范围 |
| M5 | Zhu et al. Uncovering underlying physical principles and driving forces of cell differentiation and reprogramming from single-cell transcriptomics. PNAS2024 | [10.1073/pnas.2401540121](https://doi.org/10.1073/pnas.2401540121)；[全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11348339/) | 读RNA velocity到场与景观/flux、讨论局限；未核实独立官方代码。正文accession带引用编号粘连，不照抄为数据库ID |
| M6 | MIOFlow 2.0: A unified framework for inferring cellular stochastic dynamics from single cell and spatial transcriptomics data. 2026预印本 | [arXiv2603.22564v2](https://arxiv.org/html/2603.22564v2)；[10.48550/arXiv.2603.22564](https://doi.org/10.48550/arXiv.2603.22564) | 读SDE、几何、增长、空间条件和训练；未确认正式发表或独立官方实现。HTML占位DOI不作为真实DOI |
| M7 | Fontaine et al. Dynamic Landscape Analysis of cell fate decisions provides predictive models of neural development from single-cell data. PLOS Biology2026-08-26 | [10.1371/journal.pbio.3003953](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3003953) | [GitHub](https://github.com/MarineAFontaine/Dynamic-Landscape-Analysis-DLA-)；[原归档](https://doi.org/10.5281/zenodo.15584010)。读分岔、拟合、Fig12/13与讨论；核实README/数据入口；未复跑 |
| M8 | Lv et al. Landscape control for cell fate transitions. Communications Physics2025 | [10.1038/s42005-025-02160-8](https://www.nature.com/articles/s42005-025-02160-8) | [LC](https://github.com/chunhelilab/LC)。核实摘要、给定GRN控制及代码入口；全文直接访问不完整 |
| M9 | Hajji, Corson, Keil. Quantitative guiding of developmental cell fate patterns using a dynamical landscape model. PNAS2026 | [10.1073/pnas.2521973123](https://doi.org/10.1073/pnas.2521973123)；[PubMed](https://pubmed.ncbi.nlm.nih.gov/42475567/) | 核实真实EGF/Notch温度脉冲摘要；PMC标记2027-01-20公开，不称已读全文/原始文件 |
| M10 | Liu et al. Molecular noise modulates transitions in the cell-fate differentiation landscape. npj Systems Biology and Applications2026 | [10.1038/s41540-026-00762-8](https://www.nature.com/articles/s41540-026-00762-8) | 核实发表、摘要与噪声/committor部分；全文访问不完整，代码未核实 |
| M11 | Liu et al. Learning stochastic dynamics and cell-fate landscapes from single-cell snapshots via optimal transport. DiffusionOT, Science Advances2026 | [PubMed42715336](https://pubmed.ncbi.nlm.nih.gov/42715336/)；[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13557085/) | 本轮核实正式身份和方法摘要；PMC受限。与仓库归因报告共同限定边缘/路径解释，不据论文声称推导一般可识别性 |

## 补充数据身份核查

- IRIS：Reconstructing signaling histories of single cells via perturbation screens and transfer learning，Nature Methods2026，[10.1038/s41592-026-03213-8](https://www.nature.com/articles/s41592-026-03213-8)。[官方代码](https://github.com/Pulin-Li-Lab/IRIS-signaling-inference)；hM_d4：[GSE289836](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE289836)；hM_d7/hE_d8：[GSE327767](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE327767)。核实原文检索中的accession映射与GEO描述，未完成原始样本链逐单位配对，不称已可直接执行多步训练。
- Cuomo et al. Single-cell RNA-sequencing of differentiating iPS cells reveals dynamic genetic effects on gene expression，Nature Communications2020：[10.1038/s41467-020-14457-z](https://doi.org/10.1038/s41467-020-14457-z)；[原始Zenodo数据](https://zenodo.org/records/3625024)。核实论文与公开记录身份，用于修正仓库中的未确认DOI；未据此替换任何既有数组。

## 数学理论

| ID | 原始来源 | 直接关联与读取边界 |
|---|---|---|
| T1 | Ma, Chen, Fox. A Complete Recipe for Stochastic Gradient MCMC. NeurIPS2015；[官方PDF](https://proceedings.neurips.cc/paper/2015/file/9a4400501febb2a95e79248486a5f6d3-Paper.pdf)；[arXiv1506.04696](https://arxiv.org/abs/1506.04696) | 读Eq3、Theorem1及证明。D+Q、散度修正为既有构造；保持不变分布不识别真实动力学 |
| T2 | Legoll, Lelièvre. Effective dynamics using conditional expectations. Nonlinearity2010；[10.1088/0951-7715/23/9/006](https://doi.org/10.1088/0951-7715/23/9/006)；[原稿](https://arxiv.org/pdf/0906.4865) | 读自由能/动态区别、条件期望与闭合条件；不是任意编码现成保证 |
| T3 | Augmented Transition Path Theory. JCP2022；[10.1063/5.0098587](https://doi.org/10.1063/5.0098587)；[实现](https://github.com/dinner-group/atpt) | 团队读增广状态、序列事件和Markov条件；说明committor加历史已有先行；未复现 |
| T4 | Wang, Xu, Wang. Potential landscape and flux framework of nonequilibrium networks: robustness, dissipation, and coherence of biochemical oscillations. PNAS2008；[10.1073/pnas.0800579105](https://doi.org/10.1073/pnas.0800579105) | 经典稳态景观—通量。团队核实常扩散背景；报告一般Itô式由Fokker–Planck直接推导 |

## CV / 机器学习思想迁移

| ID | 身份与原始来源 | 核实的机制与边界 |
|---|---|---|
| C1 | Olaf-World，ICML2026，PMLR306:52343–52360；[正式记录](https://proceedings.mlr.press/v306/jiang26m.html)；[原文](https://arxiv.org/html/2602.10104v2)；[代码](https://github.com/showlab/Olaf-World) | 读inverse action、SeqΔ-REPA、适配、局限；净变化项不单独监督顺序，未来推断action不等于部署action |
| C2 | Ye, Amin, Özdağlar. Learning Decision-Sufficient Representations for Linear Optimization，COLT2026，PMLR336:6924–6975；[正式记录](https://proceedings.mlr.press/v336/ye26a.html)；[原文](https://arxiv.org/html/2603.18551v2) | 读pointwise sufficiency、cutting-plane、contextual回归/margin；未确认代码。技术重复不满足独立样本条件 |
| C3 | Balestriero, LeCun, Varaku. Counterfactual World Models，2026-11-18预印本；[arXiv2611.24778v1](https://arxiv.org/html/2611.24778v1)；[代码](https://github.com/galilai-group/counterfactual-WM) | 读同事件反事实、作用通道、持续扰动及失败；已出现factual endpoint残差不等于尚未出现未来输入 |
| C4 | Inverting the Bellman Equation: From Q-Values to World Models，2026预印本；[项目页](https://inverting-bellman.github.io/)；[arXiv2606.21173](https://arxiv.org/abs/2606.21173) | 核实项目页多目标约束转移公式；全文PDF失败，不称逐式全文审读 |

## 仓库与附件

research：[固定提交](https://github.com/1-Vast/LatentWorld/tree/509bad7a9df5983c1fc007fb6b34f84480513c52/research)。

main：[固定提交](https://github.com/1-Vast/LatentWorld/tree/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f)。核查重点：src/world/model.py、transition.py、trajectory.py与src/tasks/rna_prediction.py。

实验数字的具体路径、证据等级和边界见EVIDENCE_MATRIX.csv。仓库服务器复算不计入本轮独立运行；本轮实际执行的是math_probe.py。

已读用户上传景观整理文本与截图，概括式均按原文与显式推导核查条件，未将示意图或宣传性解释当验证证据。



---

# 附录 C：仓库研究证据矩阵

| 证据 | 来源与等级 | 记录结果 | 本轮决定 | 边界 |
|---|---|---|---|---|
| readout_identifiability | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/shared-hidden-state/2026-12-11-readout-identifiability/REPORT.md)；报告+候选代码核查；本轮未重训 | 可逆中态标准化ridge等价；Jerber约96%差距由共同偏移解释 | 修正信息丢失归因 | 不排除编码前损失；数值精度和读出需分别测试 |
| held_query_allocation | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/shared-hidden-state/2026-12-11-held-query-allocation/REPORT.md)；完整报告核查 | 7D线性3.40705；核3.28697；补遗漏3.26692；真实查询7D3.34940 | 不把真实查询选维作为新机制 | 单母培养；所有RNA整前史留出未稳定超gDNA |
| sustained_estimate | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/time-and-dynamics/2026-12-11-sustained-rna-flow/COMPRESSION_RESULTS.md)；团队完整报告审查 | change .14955→.12738；仅切点估计.12883 | 分离当前估计与未来推进 | 变化误差下降不等于动力学改善 |
| diffusion_attribution | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/shared-hidden-state/2026-12-11-diffusionot-attribution/REPORT.md)；完整报告核查 | 等边际SDE/ODE路径判断平均差40.1个百分点 | 不识别个体随机路径 | 七供体来自一个留出培养池 |
| chla_choice | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/second-action-decisions/2026-12-11-choice-conditioned-state/REPORT.md)；报告+choice.py核查 | 全RNA起点regret.06662；8D预测.10225；common.09930 | 特异决策有局部信息但8D尚未承接 | 七谱系同亲本；三技术读数；药对已选择；无独立assay-day |
| spheroid_choice | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/second-action-decisions/2026-12-11-replicated-menu-state/REPORT.md)；完整报告核查 | 30菜单；错换组成0选择改变；无稳健技术孔支持反转 | 保留效应/多目标分析 | 不确认个体化第二动作选择 |
| ekar_rollout | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/shared-hidden-state/2026-12-11-clocked-snapshot-branch/REPORT.md)；团队完整报告审查 | +2h流.14940；skip.13681；direct.08799 | 本人增量须胜零增量 | 三日、少物理孔；状态可组合未验收 |
| rna_barcode | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/multistep-intervention/2026-12-11-rna-barcode-state/REPORT.md)；团队完整报告审查 | 207前史克隆组205克隆；global log双差5.3608→5.3122 | 局部RNA信息可保留 | 一个母培养；组成halfL1恶化；gDNA相对丰度 |
| fish_memory | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/multistep-intervention/2026-12-11-ap1-branch-memory/FISH_JOINT_RESULTS.md)；团队完整报告审查 | 边际共享.13510；增加联合J.14438；路线均值.15527 | 局部低容量共享有效 | 六培养单研究；缺V→V；联合坐标可靠性差 |
| fish_kernel | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/multistep-intervention/2026-12-11-fish-probability-kernel/REPORT.md)；完整报告核查 | 耦合核.16432；同边际乘积输入.16421 | 转移生成相关性不等于状态需保存联合结构 | 固定14天；内部时间未观测；已见分支仍输边际法 |
| fish_pseudotime | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/pseudotime-ordering/2026-12-11-within-stage-fish/REPORT.md)；完整报告核查 | 边际.14023；定根秩.15637；错换秩可更好 | 机制关闭 | 可重复几何不等于后缀信息 |
| ekar_pseudotime | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/pseudotime-ordering/2026-12-11-within-stage-ekar/REPORT.md)；完整报告核查 | 定根双差.21952；零交互.14182；分叉前RMS.22060 | 不升级默认动作状态 | 孔效应、跨日方向不稳、邻域超界 |
| aliquot_update | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/shared-hidden-state/2026-12-11-aliquot-innovation/REPORT.md)；完整报告核查 | 心肌开环.28314；本人D7重启.26005；另一培养.28736 | 保留培养特异观测接口 | 自然演化；gain=1等于restart；逆时窗不稳 |
| a204_clock | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/multistep-intervention/2026-12-11-factorial-functional-state/A204_CLOCK_RESULTS.md)；团队报告审查 | 反向路线留出.19909；zero.12021 | 否定特定交换/正指数实现 | 不是所有时间模型失败 |
| recovery_clock | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/time-and-dynamics/2026-12-11-held-recovery-generator/BRIDGE_RESULTS.md)；团队报告审查 | 收缩.30630；zero.30338；仿射时间.13316 | 不强制全局收缩 | 培养年龄与恢复时长共线 |
| washout_transfer | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/time-and-dynamics/2026-12-11-washout-state-transfer/REPORT.md)；团队报告审查 | 旋转.15611；hold.11577；早晚方向反向 | 不把半群当预测验证 | 单早期区间不能识别长程律 |
| external_gram | [固定报告](https://github.com/1-Vast/LatentWorld/blob/509bad7a9df5983c1fc007fb6b34f84480513c52/research/information/REVIEW.md)；外部接收报告；缺原实现和数组 | 二维多步Gram未胜强direct/静态更宽状态 | 明确外部证据等级 | 非本轮或仓库独立运行；查询主要模型生成 |
| main_native | [固定报告](https://github.com/1-Vast/LatentWorld/blob/3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f/src/world/transition.py)；main固定版本代码审查 | 已有action×state及非对角混合；trajectory已有rollout | 拒绝重复创新 | Flow生成接口和递推均值仍需统一信息契约 |
