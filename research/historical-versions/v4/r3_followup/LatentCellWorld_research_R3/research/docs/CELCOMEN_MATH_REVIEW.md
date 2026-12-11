# Celcomen 数学核验与机制验证设计

日期：2026-11-30。本文区分文献事实、直接数学推导、待验证建模假设；没有声称新机制已经通过真实数据验证。

## 1. 文献核验与可迁移部分

**核验来源。** 期刊论文为 Megas et al., *Celcomen: spatial causal disentanglement for single-cell and tissue perturbation modeling*, Nature Communications 17, 4126 (2026), DOI: [10.1038/s41467-026-69856-5](https://doi.org/10.1038/s41467-026-69856-5)。PubMed 41851134 和 PMC13149852 核对了标题、作者、发表日期与版本。其理论前身是 [ICLR 2025 官方全文及附录](https://proceedings.iclr.cc/paper_files/paper/2025/file/f8d8d09728100b1947d6add8ec625d56-Paper-Conference.pdf)。本轮已核验 2026 期刊的 PMC 正文与官方 ICLR 2025 全文；附录数学细节主要依据 ICLR 版本。期刊补充文件未逐页核验，版本差异需保留。

**文献事实。** Celcomen 用细胞内和邻接细胞之间的二阶统计约束，构造指数族分布；相应乘子构成两类交互矩阵。作者用拉格朗日力类比解释这些乘子。CCE 估计矩阵，SCE 固定矩阵并对表达状态进行优化。其理论假设包括 causal sufficiency；期刊讨论承认观察数据不足以一般地确定完整有向因果图。官方代码使用球面表达参数和平均场配分函数近似，见 [作者文档](https://celcomen.readthedocs.io/en/latest/)。本交付中的数值工具为独立实现，没有复制 Celcomen 源代码。

适合迁移的是“固定观测坐标—可检验统计约束—共享参数—新条件下验证参数功能”这一研究程序。不能直接迁移的是“只要引入两个矩阵或能量函数，就获得因果性、参数唯一性和跨条件泛化”。

**参数唯一、预测有效、因果正确是三个独立问题。** 一个错设的可识别统计模型仍可拥有唯一参数；它仍可能预测差，或者把批次与细胞类型混合造成的关联当成交互。Celcomen 的自生成—再估计实验是模型类内恢复证据，不能替代真实干预泛化验证。

## 2. 隐状态能否预测终点：必要的任务定义

设参考群体为 \(P_0\)，观测背景为 \(c\)，扰动为 \(a\)，终点群体为 \(P_1\)。要学习的是

\[
\widehat P_1=\mathcal W_\theta(P_0,a,c),
\]

不是由静态分布唯一反推物理时间轨迹。固定细胞表示 \(z=E(x)\) 能支持预测的条件，是它保留目标相关信息。例如充分条件可写为

\[
P(P_1\mid P_0,a,c)=P(P_1\mid E_\#P_0,a,c).
\]

该条件是待检验的建模假设。重建准确并不推出它；低维表示是否充分，应通过相同监督、相同读出预算、相同留出数据的 RNA/PCA/固定程序/冻结编码器预测探针比较。潜空间差于 RNA 不单独证明不可逆信息丢失，还可能反映尺度、读出类或优化不匹配。

即使准确知道 \(P_0,P_1\)，也通常不能确定唯一单细胞耦合 \(\pi(x_0,x_1)\)。两个均匀二元群体可以由保持状态或交换状态产生相同终点边缘分布。由此，非配对终点监督不能单独证明某个单细胞反事实或真实演化路径。

## 3. 一个主研究目标：固定坐标上的可复用响应机制

### 3.1 状态、机制与条件

定义固定程序 \(m_i\in\mathbb R^K\)，其基因成员、符号、归一化、缺失掩码均在训练前固定。默认随机基因组不可称为生物通路。允许源状态依样本变化；机制参数在预声明的有效域内共享。疾病改变机制是合理备择，不应强行假设所有组织共用同一参数。

参考群体的状态摘要可包括

\[
\mu_0=\frac1N\sum_i m_i,\qquad
S_0=\frac1N\sum_i m_im_i^\top,
\]

以及仅在真实空间图 \(W\) 存在时使用的

\[
C_0=\frac{M^\top W M}{\sum_{ij}W_{ij}}.
\]

这里 \(M\in\mathbb R^{N\times K}\)，图必须限定于可信物理切片；无自环。\(S_0\) 是二阶原始矩，\(\Sigma_0=S_0-\mu_0\mu_0^\top\) 是总体协方差。样本协方差估计时须清楚区分 \(N\) 与 \(N-1\)。空间 \(C_0\) 不等于普通协方差；有向图不能不经说明就对称化。若要无向对称矩阵，应显式使用 \((C_0+C_0^\top)/2\)。

现有仿射响应 \((m_i\odot\alpha+\beta)(I+H)\) 的群体均值只依赖 \(\mu_0\)。加入固定二阶基函数后，可在不增加 Transformer 的条件下检验异质性是否提供独立预测信息。仅加入邻居均值也有退化：在规则双随机图上，平均邻居状态与 \(\mu_0\) 相同。必须选用可区分空间配对的统计量，或明确只估计局部条件响应。

### 3.2 最小可识别线性族

对每个独立实验群体 \(j\)，定义目标程序均值变化 \(Y_j=\mu_{1,j}-\mu_{0,j}\)。用固定 action 对比 \(q_j=q(a_j,c_j)-q(a_{0,j},c_j)\)，令

\[
\psi_j=q_j\otimes\operatorname{features}(\mu_{0,j},S_{0,j},C_{0,j}).
\]

固定低维基函数而不是学习任意旋转；没有空间数据时删除 \(C_0\) 块，不补造图。模型写为

\[
Y=B\Gamma+\Psi\Theta+\varepsilon,
\]

其中 \(B\) 是事先声明的 nuisance 设计，容纳简单 action 主效应、背景和允许的参考项；\(\Psi\) 承担状态依赖/空间依赖交互；\(\Theta\) 跨条件共享。action 全零时响应应精确为零，不能被无约束截距破坏。背景既参与 \(B\) 又参与 action 交互时，必须审查重叠列。

固定 \(B,\Psi\) 时，消去 nuisance 得到

\[
R_B=I-BB^+,\qquad \widetilde\Psi=R_B\Psi.
\]

**直接数学结论：** 若 \(\widetilde\Psi^\top\widetilde\Psi\succ0\)，则最小二乘族内的 \(\Theta\) 唯一。如果秩不足，存在非零 \(V\) 满足 \(\widetilde\Psi V=0\)，不同机制参数给出相同可观测拟合，不能声称参数已经识别。此结论识别的是固定模型族内的响应算子，不是生物学因果图。

必须报告列数、有效秩、最小奇异值、条件数和空空间维度。高维二阶特征通常大于独立群体数，应预先限制基函数数目。训练正则 \(\lambda\|\Theta\|_F^2\) 可保证优化解唯一，但不能补充缺失信息，因此不能将 ridge 造成的 Hessian 正定作为“数据可识别”的证据。

若额外施加 \(\|\Theta\|_F\le R\)，可得到凸约束估计；\(R\) 必须由训练/内层验证确定。其作用是控制外推响应幅度，不提供因果性。建议同时报告无约束和有界基线，不预设有界更优。

### 3.3 Transformer 的位置

先固定编码器和基函数验证共享响应是否有独立功能，再允许一个受限的状态依赖 gating。Transformer 可以预测机制参与系数或读取已知 action/context，但不能同时任意旋转程序坐标、任意重写 \(\Theta\)、并通过自由残差绕过机制，再把某个矩阵解释为唯一机制。

低秩 \(U\operatorname{diag}(\gamma_i)V^\top\) 降参数量不等于消除不识别；缩放、置换及部分旋转仍可能保留有效算子。稳定性优先比较固定坐标下的有效响应函数及其 Jacobian，而不是单个因子列。

## 4. 相对熵与“广义力”：先做一个便宜的可证伪对照

令 \(q_0(m\mid c)\) 为参考分布，求

\[
\min_p D_{KL}(p\|q_0)\quad\text{s.t.}\quad E_p[T(m)]=t(a,c).
\]

在可行、可积且有限对偶解存在时，得到

\[
p_\lambda(m\mid c)=q_0(m\mid c)\exp[\lambda^\top T(m)-A(\lambda,c)],
\quad A=\log E_{q_0}e^{\lambda^\top T(m)}.
\]

\[
\nabla A=E_{p_\lambda}T,\qquad
\nabla^2 A=\operatorname{Cov}_{p_\lambda}(T).
\]

\(\lambda\) 是约束的对偶变量，可理解为改变统计约束的边际代价。令 \(I^*(t)=\min_{p:E_pT=t} KL(p\|q_0)\)，在可微条件下 \(\nabla_t I^*(t)=\lambda\)。这是可严格迁移的“广义力”含义；它不等于蛋白结合力、时间速度或因果效应。

一个特别便宜的检验选择 \(T(m)=m\)：

\[
\frac{\partial E_{p_h}[m]}{\partial h}=\operatorname{Cov}_{p_h}(m),
\qquad \Delta\mu\approx\Sigma_0h(a,c)\quad(h\approx0).
\]

若 \(q_0=\mathcal N(\mu_0,\Sigma_0)\)，则线性倾斜精确给出 \(\mu_a=\mu_0+\Sigma_0h\)，协方差保持 \(\Sigma_0\)。这为“同均值、不同异质性产生不同均值响应”提供数学上清楚的候选机制，而无需加入大型能量网络。它仍是强假设：细胞类型混合、批次、技术噪声也会改变协方差，因此必须比较 source-specific shrinkage covariance、diagonal covariance、pooled covariance、permuted covariance，以及普通 mean+action Ridge/KRR。

若加入二次倾斜 \(\frac12m^\top Qm\)，Gaussian 参考下必须满足 \(\Sigma_0^{-1}-Q\succ0\)，才能归一化。否则分布不存在。实际计算需对称化、特征值/Cholesky 检查，禁止把失败结果当有效密度。

**两个额外限制。** 相对熵的有限解要求 \(p\ll q_0\)。若 \(q_0\) 是有限参考细胞的经验分布，重加权只改变已有细胞权重，不能生成 support 外的新状态。用平滑 Gaussian 参考可扩大支持，但引入了新假设。并且预测阶段不能使用真实目标均值 \(t\) 来解倾斜；\(h\) 或 \(t\) 必须仅由训练得到的 action/context 映射给出。目标约束直接参与只可标为 oracle。

## 5. action 接入：保留机制、改变外部条件

Celcomen 的局部 gene-clamp 是已知坐标约束。药物不是一个可自动等同于目标基因置零的 clamp：抑制蛋白活性、转录变化、剂量和多靶点效应不等价。

建议 action 分为已知化学/靶点/剂量特征及其缺失 mask，并以参考 action 做差。剂量单位必须统一；零剂量或 vehicle 控制映射清楚；未知靶点不可写成负证据。context 仅允许治疗前或同时可获得的资料；未来表达、实验终点标签不能偷偷进入 action。对于从未见药物，纯 ID embedding 没有外推基础，需要独立来源的化学或靶点描述；这也只是提供可共享输入，不自动保证可预测。

先用“固定 action 特征 + 共享有限响应算子”检查可识别性和跨条件作用。若拟合一个任意 action encoder 与任意矩阵乘积，则二者可互相吸收变换，必须把有效乘积作为研究对象，不能逐参数赋予唯一生物意义。

## 6. 非配对与空间：OT 的作用及边界

[CellOT 原始研究](https://doi.org/10.1038/s41592-023-01969-x)将非配对群体响应视为分布映射，并借助传输代价选择映射。当前项目也可用平衡 Sinkhorn 对预测与观测终点的经验分布计算差异，或在训练集合内生成 soft couplings。OT 不会凭空提供真实单细胞前后配对；其选择依赖代价、熵正则与生物先验。

应分开两个用途：分布评价/训练损失，不要求真实单细胞配对；用 coupling 解释具体命运，则需要额外验证。禁止拿测试目标构造 coupling 后又把传输后的结果宣称纯输入预测。source/target 不同组织的原始坐标不可直接做欧氏配对；无注册或共享结构证据时，空间几何只在各自样本内使用。

细胞数变化可由捕获效率、分层抽样和真实死亡/增殖共同造成。没有可信绝对数量或组成测量时，不应仅因两侧细胞数不同就把 unbalanced OT 的质量差解释成死亡率。

## 7. 机制必须通过的对照链

| 对照 | 排除的替代解释 |
|---|---|
| Zero（重新训练非机制部分） | 机制分支是否必要，而非推断时破坏分布造成性能掉落 |
| Frozen static | 静态参数是否能直接迁移 |
| Fine-tuned static | 静态初始化是否有用 |
| Tethered static | 有限修正是否优于全冻结和全自由 |
| Random trainable，同预算 | 好处是否只是额外参数化 |
| Random frozen / degree-spectrum matched | 好处是否只是随机特征映射或平滑 |
| Permuted programs / graph，重新训练 | 生物程序语义或真实空间配对是否有独立作用 |
| Condition-only、source-only | action/source 是否被绕开 |
| Source covariance diagonal / pooled / permuted | 个体异质性是否真的承担预测功能 |
| Oracle source/target representation probes | 编码、解码或响应哪个环节造成瓶颈 |

Frozen 或 fine-tuned 优于 zero 仍不足以证明静态知识迁移，必须优于相应 random/不共享对照。推断干预量化当前网络依赖，重新训练消融检验该模块是否不可替代，二者不能混为一个结论。

至少分别评价留出背景、留出 action、action×背景新组合；如果现有数据只有一个 action，只能验证背景泛化。Parse 的单发布条件不能支持未见 action 泛化。Jerber 供体留出但共享培养池也不是独立培养环境泛化。空间静态掩码收益不能替代空间扰动终点收益。

## 8. 指标与通过条件

**RMSE 应保留，但仅覆盖目标均值。** 在固定实测基因、共同预处理和相同参考下，目标均值 RMSE 与 Δ-RMSE 代数相同；二者不是两条独立证据。Δ Pearson/Spearman 补充方向信息，但真效应近零时不稳定，需报告 NA 和幅度。

分布侧报告 Energy Distance、固定带宽 MMD²、预固定投影 Sliced W1、方差/协方差误差；空间侧报告真实图的跨邻域统计或局部响应误差。所有超参数和归一化在训练/验证冻结。Energy Distance 与可学习 EBM 是不同概念。经验 V-statistic 与 U-statistic 必须分别标记；U 型估计可小于零，不应偷偷截断。相同样本数、相同生成预算和独立群体宏平均是公平比较的前提。

**机制主指标应是独立增益，而非矩阵漂亮程度：**

\[
\Delta R=R(\text{matched baseline})-R(\text{shared mechanism}).
\]

按真正独立 donor/pool/component/section 计算配对差，再报告独立单位级置信区间。训练种子和细胞不是生物重复。排名稳定、正负号一致、参数/Jacobian 稳定性可作辅助证据；真实生物网络恢复需干预或可信外部证据。

最小成功标准：锁定数据与模型族；设计矩阵信息量足够；机制相对同输入强基线有预声明实用增益；跨条件测试不靠目标信息；zero/random/permuted 与形状对照排除简单替代解释；解码支持合法性通过。若 RNA 强基线仍明显领先或 decoder oracle 已产生大误差，优先解决表示/读出，不应宣称机制获胜。

## 9. 可落实的研究包结构建议

只保留一个主线：**“固定状态坐标中的跨条件响应机制及其可识别性检验”**。相对熵/易感性作为低成本候选对照；空间作为有数据时启用的机制块。

- 核心可晋升：数据契约、train-only 统计、mask/覆盖检查、预测与 oracle 边界、固定统计与设计矩阵诊断、可靠指标、支持检查、晋升门槛。
- research 保留：二阶状态×action operator、易感性响应、static/frozen/tethered/fine-tuned 实验、OT 损失/对齐消融。
- 暂不晋升：任意神经 EBM、大型 Transformer 扩容、未验证低秩动态机制、单细胞真实反事实声明。

## 原始文献链接

1. Celcomen 2026：[期刊 DOI](https://doi.org/10.1038/s41467-026-69856-5)，[PMC 正文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13149852/)。
2. Celcomen ICLR 2025：[官方全文及附录](https://proceedings.iclr.cc/paper_files/paper/2025/file/f8d8d09728100b1947d6add8ec625d56-Paper-Conference.pdf)。
3. Celcomen 作者文档：[官方文档](https://celcomen.readthedocs.io/en/latest/)。
4. Wainwright & Jordan, Graphical Models, Exponential Families, and Variational Inference：[作者 PDF](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf)。指数族与凸对偶的数学背景。
5. Peters, Bühlmann & Meinshausen (2016), Causal inference by using invariant prediction: identification and confidence intervals：[DOI](https://doi.org/10.1111/rssb.12167)。跨环境检验不能脱离原方法假设而继承因果保证。
6. Bunne et al. (2023), Learning single-cell perturbation responses using neural optimal transport：[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10630137/)。

本文件中的最小线性响应族、rank 审计、对照矩阵和代码晋升判断为针对本项目的推导与研究建议，不能写成 Celcomen 作者已证明的结论。

## 10. 已收敛实现的完整公式：易感性算子与证据协议

### 10.1 有限支持且非均匀参考权重的精确响应

取参考样本 \(m_1,\ldots,m_N\in\mathbb R^K\)，权重 \(r_i\ge0\)、\(\sum_i r_i=1\)。仅保留 \(r_i>0\) 的支持。参考分布与条件倾斜分别为

\[
q_0=\sum_i r_i\delta_{m_i},\qquad
w_i(h)=\frac{r_i e^{h^\top m_i}}{\sum_\ell r_\ell e^{h^\top m_\ell}},\qquad
\mu(h)=\sum_i w_i(h)m_i.
\]

直接求导：

\[
\frac{\partial w_i}{\partial h}=w_i(m_i-\mu(h)),
\quad
\frac{\partial\mu}{\partial h}
=\sum_i w_i m_i(m_i-\mu)^\top
=\sum_i w_i(m_i-\mu)(m_i-\mu)^\top.
\]

因此这是**概率加权总体协方差**，没有 \(N-1\) 修正。均匀权重时分母是 \(N\)。用无偏样本协方差估计未知总体易感性是另一选择，必须与有限经验分布的精确导数区分。

\[
\mu(h)=\mu_0+\Sigma_0h+O(\|h\|^2).
\]

有限支持使 log-partition 对所有有限 \(h\) 存在，但不能使不在凸包内的均值目标变得可达。若全部 \(m_i\) 位于一个低维仿射子空间，\(\Sigma(h)\) 沿正交方向恒为零，这些 field 分量无法从分布识别。目标接近凸包边界时，所需 field 可发散，ESS 可趋近 1。

实现应使用 \(\log r_i+h^\top m_i\) 的 logsumexp，不对 log-ratio 随意截断；记录 ESS \(1/\sum_iw_i^2\)、最大权重、均值位移、加权协方差、reference-support 标签。大 field 下数值稳定不代表统计可信。按权重重抽样是离散分布采样，不应叫“生成支持外细胞”。

### 10.2 共享机制与变化状态的分解

保持 action 描述维数 \(A\) 小且语义固定，列向量 \(q_j=\Delta a_j\in\mathbb R^A\)。拟合

\[
\Delta\mu_j=\Sigma_jH_sq_j+C_jH_nq_j+Gq_j+\epsilon_j,
\qquad H_s,H_n,G\in\mathbb R^{K\times A}.
\]

这里 \(\Sigma_j\) 和 \(C_j\) 是随参考群体变化的已观测状态摘要；\(H_s,H_n\) 是在预声明适用域内共享的响应机制候选；\(Gq_j\) 是普通 action 主效应的竞争性 nuisance。\(H_s\) 不等于静态 precision，也不能从静态关联矩阵名称推断其生物学方向。

第一项来自“action 映射为外部 field”的小扰动近似，仍须验证此结构是否适合数据。第二项是**额外空间响应假设**，不是单细胞 \(\partial\mu/\partial h=\Sigma\) 恒等式直接推出。若用整个组织联合最大熵模型，精确导数应涉及不同细胞状态的联合协方差；用图加权交叉统计 \(C_j\) 替代它需要另行假设与对照。该空间项未经真实空间扰动终点检验时，应明确 research-only。

### 10.3 精确的向量化设计与混淆条件

按列堆叠矩阵元素，令 \(\theta_s=\operatorname{vec}(H_s)\)。恒等式

\[
\Sigma_jH_sq_j=(q_j^\top\otimes\Sigma_j)\theta_s
\]

给出每个群体的 \(K\times KA\) 设计块 \(X_{s,j}=q_j^\top\otimes\Sigma_j\)。空间块同理 \(X_{n,j}=q_j^\top\otimes C_j\)，nuisance 块为 \(B_j=q_j^\top\otimes I_K\)。把所有群体堆叠后，对 \(X=[X_s,X_n]\) 用 \(R_BX\) 审计信息秩。实现的 row-major flatten 必须相应改变 Kronecker 顺序，不能混用。

几个必须有数值测试的退化：

1. **参考协方差恒定。** 若 \(\Sigma_j=\bar\Sigma\)，则 \(\bar\Sigma H_sq_j\) 可以完全吸收到 \(G'q_j\)，机制相对 action-only 无独立参数意义，\(R_BX_s=0\)。
2. **只有一个 action 方向。** 若所有 \(q_j\) 共线，只能约束 \(H_sq\)，不能恢复完整 \(H_s\)，也不能证明新 action 方向泛化。将同一 action 对多位供体复制不增加 action 秩。
3. **空间统计共线。** 若 \(C_j=\kappa\Sigma_j\) 且 \(\kappa\) 恒定，则只识别 \(H_s+\kappa H_n\)，不识别自身和邻域两者。
4. **二阶矩与背景绑定。** 若背景 nuisance 可以完整解释所有协方差变化，残差设计仍可秩亏。删掉 nuisance 使矩阵满秩不是解决混淆，而是改变假设。
5. **无观测变异。** 完全常量程序/掩码缺失不能仅靠加 jitter 构造“可识别”方向。Jitter 可以用于数值运算，审计必须保留原始统计秩。

### 10.4 最先执行的对照

共享 field 映射固定后，比较每个 source 的 shrinkage covariance、diagonal covariance、training-pooled covariance、program-permuted covariance、跨 source 置换 covariance，以及普通 mean+action Ridge/KRR。调参预算相同，所有预处理只用训练集。

静态迁移在这一版本首先解释为“静态观测提供的 covariance/susceptibility 统计能否在终点监督下复用”。若未来引入从静态训练得到的参数，应另设 frozen / shrinkage / pooled / diagonal / permuted / independently fitted 对照，且不把静态 precision 与 response field map 强行设为同一矩阵。

两个候选贡献因此明确为：

1. 固定坐标中的状态依赖易感性响应：变化的状态统计与共享 action-response 机制分离。
2. 机制证据协议：投影后信息秩、破坏/迁移对照和严格跨条件验证一起限定可支持的结论。

第二点是研究框架与验证贡献，是否足以成为论文创新要看其新理论结果和实验发现，不能仅凭包装实验流程称为新算法。Transformer、动态低秩机制与 EBM 均可暂缓。
