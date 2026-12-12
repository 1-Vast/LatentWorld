# DynaVelo 的方向信号从哪里来

2026-12-12 · 文献和源码静态复核。四个 DOI 中对应的是 Karbalayghareh、Pelzer、Chin 等的 [Nature Biotechnology 正式版，2026 年 10 月 21 日](https://link.springer.com/article/10.1038/s41587-026-03348-1)，DOI [10.1038/s41587-026-03348-1](https://doi.org/10.1038/s41587-026-03348-1)。下文式号均按正式版。源码锁定在 [c82ed77d](https://github.com/karbalayghareh/DynaVelo/commit/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc)，论文另列出 [Zenodo 归档](https://doi.org/10.5281/zenodo.22760121) 和[预处理数据](https://doi.org/10.6084/m9.figshare.29169602)。

**训练里有显式方向监督。** 参考方向来自同批单细胞的剪接信息和 scVelo 拟合。论文的多组学模型用 RNA 方向约束联合动力学，再使 RNA 和基序速度在细胞之间呈现相似的夹角结构。两项中只有前一项直接给出正负方向。没有逐细胞连续观测的速度真值。

## 参考方向的来源

1. **实际观测。** 同一细胞的 RNA 表达和 ATAC 衍生的 chromVAR 基序可及性分数。根据正式版 Methods 的 *Spliced and unspliced counts*、*Estimated RNA velocities by scVelo* 和 *Genes used in DynaVelo models*，Velocyto 读取 CellRanger 结果，得到已剪接和未剪接计数。作者对不同样本分别估速。每样本约 400–1,000 个基因有速度参照，DynaVelo 所用高变基因、速度基因、转录因子和指定基因的并集约 3,000–4,000 个。
2. **速度估计。** [预处理笔记本 236–252、351–370 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L236-L370) 合并计数层并按各层中位深度归一化，对表达矩阵取 log1p。[3253–3280 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L3253-L3280) 和 [4532–4571 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L4532-L4571) 的两个处理段均启用 dynamical，关闭 stochastic。每样本 shared counts 门槛设为 10，先用 2,000 个高变基因建 30 主成分、30 邻居图，再移除高变基因标记、计算邻域矩、调用 `recover_dynamics(use_raw=False)` 和 `velocity(mode='dynamical', filter_genes=False, use_highly_variable=False)`。建图用高变基因，估速允许更广基因集合。
3. **方向假设。** [scVelo 的剪接动力学](https://scvelo.readthedocs.io/en/stable/about.html) 用未剪接量 $u$、已剪接量 $s$ 及转录、剪接、降解速率描述变化，

$$
du/d\tau=\alpha_k(\tau)-\beta u,\qquad ds/d\tau=\beta u-\gamma s.
$$

   [Bergen 等](https://link.springer.com/article/10.1038/s41587-020-0591-3) 和 [recover_dynamics 文档](https://scvelo.readthedocs.io/en/stable/scvelo.tl.recover_dynamics.html) 说明如何估计速率及细胞所处阶段。上式解释速度来源，实际估计还涉及邻域平滑、尺度和拟合状态。若邻居混合不同动力学、采样未覆盖必要阶段，或基因速率假设失效，参照方向可能出错。正式版 *Hyperparameter selection* 要求先以领域知识核对主要轨迹。
4. **监督输入。** [MultiomeDataset 35–72 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/dynavelo/models.py#L35-L72) 从已处理的 RNA `.layers['velocity']` 读取估计，为每个细胞按非 NaN 位置构建掩码，缺失补零。训练用基因空间向量。UMAP 箭头和 scVelo 的细胞潜时间都没有进入这一损失。公开笔记本展示了多个预处理段，单靠这些代码不能逐项认证最终发布矩阵如何筛掉每个低可靠基因。

## 训练时究竟比较了什么

- 正式版式 (1)–(4) 将联合状态写成 $z=(z_x,z_y)$。两部分的导数都依赖联合状态。每个细胞的初态和潜时间由其观测推断，先验分别为标准正态和 $\mathrm{Beta}(2,2)$。[默认设置](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/dynavelo/models.py#L279-L299) 取两组各 50 维。[前向 403–479 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/dynavelo/models.py#L403-L479) 采样、积分至该细胞的潜时间，通过自动微分求解码器 Jacobian，得到**观测空间均值的切向量**，

$$
\widehat v_x=J_{g_x}(z_x) f_{z_x}(z_x,z_y),\qquad
\widehat v_y=J_{g_y}(z_y) f_{z_y}(z_x,z_y).
$$

- 正式版式 (5)–(9) 与[训练循环 721–756 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/dynavelo/models.py#L721-L756) 对应。设批量大小为 $B$，$M_i$ 为有效基因掩码，$v_i^*$ 为 scVelo 估计。略去数值稳定项，代码中的两个批损失为

$$
L_{\rm dir}=-\frac1B\sum_i\cos(M_i\widehat v_{x,i},M_i v_i^*),
\qquad
L_{\rm pair}=\frac1{B^2}\sum_{i,j}(K^x_{ij}-K^y_{ij})^2,
\quad K^m_{ij}=\cos(\widehat v_{m,i},\widehat v_{m,j}).
$$

   式 (7) 逐细胞对齐，式 (8) 用未掩码的预测向量，在每个模态内分别算细胞对相似度。它不要求两模态特征维度相同。两项默认系数各 $10^4$，与高斯重建和初态、时间两项 KL 一起反传。代码仅对重建项显式乘细胞权重。两个 KL 默认各 $10^3$，论文对扰动预测另报告过 1。系数大小本身不能说明哪项梯度占优。[RNA 单模态训练 582–609 行](https://github.com/karbalayghareh/DynaVelo/blob/c82ed77d4c3719c7e839c0a7fd66c22e132f72dc/dynavelo/models_rna.py#L582-L609) 也保留式 (7)，移除式 (8)。

## “真值”与可辨识边界

[补充说明第 3–4 页及图 S5b](https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM1_ESM.pdf#page=4) 用约 2,700 个留出细胞比较多组学和 RNA 单模态，文中称作真值的参照就是 scVelo。说明先称余弦，随后将均值称作 Pearson，两个名称不能直接互换。正式版 *Model training and inference details* 写明每个基因型或样本内随机分出 10% 细胞做验证和早停。该设计不能证明未见供体、未来时钟或个体干预的预测能力。按样本预估速度后再拆细胞，还可能共享邻居和速率估计。

[作者审稿回复第 3 页](https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM3_ESM.pdf#page=3) 承认缺少直接的速度真值读数。[第 9 页](https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM3_ESM.pdf#page=9) 解释为何核查主要轨迹，[第 13 页](https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM3_ESM.pdf#page=13) 说明本研究单时点快照需要额外方向信息。补充说明还指出 ATAC 单模态缺少类似方向参照。由此可得以下限定。

- 对非零向量，式 (7) 对逐细胞正倍缩放不敏感，未覆盖的基因不受这一项直接约束。式 (8) 在任一模态的全部速度同时取反或作共同正交变换时不变。即使两个相似度矩阵完全一致，基序整体正反仍不能由式 (8) 单独决定。这是对损失项的结论，其他数据和结构可以进一步约束模型。
- 一个精确反例可令隐初态为二维标准正态，时钟独立，向量场为 $f_\pm(z)=\pm(-z_2,z_1)$。每个时点的边际分布相同，使用相同解码器时所有快照分布相同，对应位置的切向量却反向。两模态可各用一对旋转坐标。两场也有相同的速度夹角矩阵。可靠的非零 RNA 方向才有机会排除其中一场。即使定向成功，隐坐标仍允许如轴置换等重参数化，潜时间也没有换算成小时。
- 正式版式 (14)–(16) 考察速度输出对输入的灵敏度，式 (17)–(18) 在改动表达或基序输入后比较预测速度差。它们与式 (4) 的解码器 Jacobian 作用不同。真实扰动样本能检验特定群体预测，一条局部速度差不能直接识别同一个体在两套未来日程下的结局。

## 对现有实验的迁移建议

以下为本项目的拟议检验，未运行实验。

**Biddy RNA。** [现有提取脚本](../biddy_input.py#L52-L97) 按同一 D0 祖先聚合各日细胞的 log1p 表达，提供群体均值，不含剪接层。D9 到 D12 的 72 小时、D12 到 D28 的 384 小时均值差分可作为训练侧群体位移，包含组成变化、存活选择与抽样噪声。它无法替代单细胞切向量。即便有同一对象的连续轨迹，有限时间差分也只是区间平均导数。若预测和目标共用实测起点 $x_0$，则

$$
\left\|\frac{\widehat x_1-x_0}{\Delta}-\frac{x_1-x_0}{\Delta}\right\|^2
=\frac{\|\widehat x_1-x_1\|^2}{\Delta^2}.
$$

在这种条件下加差分平方损失只会重加权终点。改用多基因位移余弦改变误差几何，标签信息仍来自相同端点。若有独立剪接数据，先验证基因轴、表达变换和时间单位能否对应。例如 log1p 坐标的导数需乘 $1/(1+x)$，逐基因缩放可以改变余弦。估计邻居、速率和可靠基因集合时隔离训练折，不能让留出供体未来细胞参与。盲推只读 D9，实测 D12 重启单列。

**EKAR。** [现有四臂设计](../POSITION_TRIAL.md#L26-L42) 已有物理时钟。每半小时的孔均值为标量，当两边绝对值超出稳定项时，标量余弦退化为符号乘积，对预测几乎处处梯度为零。可比较平滑的有符号增量误差与原轨迹损失，也可联合评价多个时段的增量方向。后者量化时间形状。盲推的趋势特征只能来自 $b_{18:20}$，不得用跨过起点的中心差分或平滑窗。真实 $b_{21:22}$ 仍只用于训练、评分或重启。

**最低判别对照。** 给状态递推与等预算直达相同起点、时钟、训练时点和方向损失，分别比较无方向项、原方向、反向及同动作同时间块内错配方向。用 D+ 控制多时点共享监督，用 DΣ 控制逐段累积，再与 O、S 比较。主判据仍是隔离留出组的开放推演终点和有实测分支时的分支差。若直达获得相近改善，只能支持方向损失有用。若错配后仍有改善，应先检查共同时间趋势。若只在实测重启时改善，证据属于增加观测的价值。
