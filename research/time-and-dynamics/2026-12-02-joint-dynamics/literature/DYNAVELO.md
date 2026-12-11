# DynaVelo 怎样从同一细胞的 RNA 和 motif 快照估计时间与速度

**论文图中的 50+50 维、双模态时间后验、联合状态驱动的两支向量场和四类损失，都有正文和发布代码支持。** 最容易误读的是“起点”。作者只观测到一个时刻的同一细胞，把该快照的 RNA 和 motif 分别编码为这个细胞潜在起点的后验，再通过二者联合估计它处于轨迹的时间。对未测未来表达做预测时，必须另外指定预测当下可见的起点和时间跨度。[Fig. 1a 与 Methods][paper] · [三个后验的训练前向][enc-forward] · [轨迹生成接口][trajectory]

Karbalayghareh 等发表于 *Nature Biotechnology*，在线发表日期为 2026-10-21，核对日期为 2026-12-02。下文以期刊版本、补充说明 S1–S5 与作者发布的 `v1.0.0` 为依据。固定提交是 `0503dc0673fc206b5f3e1b2f426bb26b65440c16`。对照期刊给出的归档和仓库 `c82ed77d4c3719c7e839c0a7fd66c22e132f72dc`，两个版本的核心模型、训练演示、预处理 notebook 的 Git blob 相同。本次核验覆盖代码、公式及作者报告的结果，没有重跑作者模型。新项目的判据单独标明。[期刊][paper] · [补充 PDF][sup] · [Zenodo][archive] · [固定源码版本][tag]

## 十个问题的证据矩阵

| 问题 | 作者实际使用的数据或计算 | 对图与结果的解释 | 直接证据 |
|---|---|---|---|
| 1. RNA 的观测值是什么，哪些基因进入模型？ | \(x\) 为同一细胞按总量归一化后取 `log1p` 的表达。训练基因取 2,000 个高变基因、当样本中约 400–1,000 个有速度估计的基因、约 200 个表达的 TF 及约 20 个研究关注基因的并集。 | 论文报告典型规模约 3,000–4,000 个基因，具体样本可以不同。重建头学习归一化表达的单位。 | [RNA 处理][rna-method] · [基因并集][genes-method] · [预处理代码][rna-prep] |
| 2. RNA 速度监督如何得到？哪些数据可见？ | Velocyto 提供已剪接和未剪接计数。作者对各生物样本分别运行 scVelo dynamical 模式。其按细胞、基因给出的有效速度提供方向监督。 | `forward(x,y)` 只接收 RNA 和 motif。训练时另传 `velocity` 及其非缺失掩码给损失函数。scVelo 参考值来自分子计数和邻域模型，不能当作逐细胞实测未来位移。 | [scVelo 方法][velocity-method] · [样本内邻域及动力学][scvelo] · [数据和掩码][dataset] · [训练调用][loss] |
| 3. motif 的含义、配对和样本批次怎样处理？ | \(y\) 为同一细胞的 chromVAR motif accessibility z 分数。论文用 ATAC 的 LSI 邻域 15 个近邻平滑。约 2,100 个 motif 经 TF 表达覆盖和对应 motif 选择后约余 200 个。 | 该量代表序列 motif 的可及性偏离。配对由相交细胞标识及行序约束完成。示例联合挑高变基因时使用 `Sample`，scVelo 按样本运行，DynaVelo 的公开前向接口也没有 batch 协变量。 | [motif 方法][motif-method] · [行对齐][paired] · [motif 选择][motif-filter] · [演示检查][demo-input] |
| 4. 两个 50 维及“三个编码器”具体是什么？ | 默认 \(d_x=d_y=50\)。RNA 和 motif 各经独立的线性层和 GELU，再各有均值与 Softplus 标准差输出头，得到两个对角高斯起点后验。第三项是联合时间后验。 | 两份 50 维向量拼成 100 维。若按代码数前端，有 RNA 初态、motif 初态、RNA 时间、motif 时间四组独立参数。`sigma` 在采样中乘标准正态噪声，在 `Normal` 中作为 `scale`。 | [Methods 架构][architecture] · [默认维度][defaults] · [四组前端和输出头][heads] · [起点采样][enc-forward] |
| 5. 时间编码器读取什么？怎样采样及导出时间？ | 时间分支以同一快照 \(x,y\) 的独立嵌入拼接为输入，两个正值形状参数给出 \(q(t\mid x,y)=\mathrm{Beta}(\alpha,\beta)\)。先验为 \(\mathrm{Beta}(2,2)\)，训练用 `rsample()`，固定推断取 \(\alpha/(\alpha+\beta)\)。 | 模型时间 \(t\in(0,1)\)，先验均值 0.5，方差 0.05。`latent_time_mean` 保存单细胞后验均值；导出的 `latent_time` 将本次输入细胞的均值排成 0 到 1 的等距秩，包含两端点。模型没有把实验采样小时输入时间头。 | [先验][priors] · [训练时间][enc-forward] · [固定模式][fixed] · [输出字段][time-export] |
| 6. 两支向量场如何依赖 RNA、motif 和时间？ | 默认每支都读取完整 \(z=[z_x,z_y]\)，分别做 \(100\to200\to50\) 的 Linear–GELU–Linear 映射。两份输出拼成 \(\dot z\)，可以通过另一模态的状态改变自身速度。 | 默认自治场 `forward(t,z)` 的计算只使用 `z`。选项 `time_variant=True` 会切换成把 \(t,z\) 拼接后共同预测两份导数的单网络，结构随该选项改变。 | [两支默认向量场][field] · [时间变体][time-variant] · [构造器分支][field-choice] |
| 7. 每个细胞怎样积分到自己的时刻？ | 训练把一批细胞的采样时间排序、前置 0，以 `torchdiffeq.odeint_adjoint` 的 `dopri5` 积分，绝对和相对容差均为 \(10^{-7}\)。随后依原索引为每个细胞取自己的解及导数。 | 相邻细胞只是共享求解器输出时间网格；各轨迹仍从各自的 \(z_i(0)\) 出发。独立的 `generate_trajectory()` 接受某个终末细胞的观测、抽样其潜在起点，用 `dopri8` 及 \(10^{-9}\) 容差生成给定网格上的轨迹。 | [adjoint 导入][adjoint] · [排序与取回][solve] · [生成接口][trajectory] |
| 8. 如何由潜在速度得到观测空间速度？ | RNA 解码器为线性层接 ReLU，motif 解码器为线性层，分别重建 \(x\) 和允许有符号的 \(y\)。在当前潜状态，\(v_x=J_{g_x}(z_x)\dot z_x\)，\(v_y=J_{g_y}(z_y)\dot z_y\)。 | 数学上是雅可比向量积。发布实现通过 `vmap(jacrev(decoder))` 显式构造逐细胞 Jacobian，再用 `torch.bmm` 乘潜速度。输出单位为归一化表达或 motif z 分数每单位潜时间。 | [正文式 (3)–(4)][model] · [解码层][decoders] · [Jacobian 与乘法][jac] |
| 9. 图中的四个损失各自约束什么？ | 重建为双模态 Gaussian NLL，方差均为 0.01。RNA 方向项取有效坐标上的逐细胞负余弦。模态一致项比较两张细胞对的速度余弦矩阵。正则为初态和时间后验各自对其先验的 KL。 | 默认速度、一致性权重各 10,000，两个 KL 各 1,000。代码仅在两项重建 NLL 上施加批内归一的细胞类型反频率权重。余弦项本身对正比例缩放不敏感。 | [正文式 (5)–(9)][model] · [默认值][defaults] · [类型权重][weights] · [四类损失逐行实现][loss] |
| 10. 有无测试终点信息进入，结果支持什么？ | 对已观测测试细胞，模型由其 \(x,y\) 同时推断起点和时间，测试速度参考值只参与评分。演示先读取预处理文件，再在每个样本内随机留 10% 细胞，训练中用其损失调学习率、早停和选权重。 | 该划分评价同一群体中已观测细胞的快照动力学；这 10% 是验证集。若将未来终点编码以取得 \(t\) 或 \(z(0)\) 再声称从起点预测，就使用了待预测信息。整队列预处理和时间百分位也影响对真正跨样本外推的判断。 | [随机拆分][split] · [选权重][selection] · [推断调用][eval] · [补充同条件跨样本检验][sup] |

## 从计数到训练样本

正文的 RNA 质控包括每细胞至少 200 个基因、1,000 至 10,000 个 UMI、线粒体比例低于 25%。训练演示直接加载已处理的两份 AnnData。公开预处理 notebook 还读入已有元数据，在展示的代码段可见最低 UMI 过滤及分别把 `X`、`spliced`、`unspliced` 的总量缩放到各自文库深度中位数，随后仅对 `X` 取 `log1p`。联合分析示例设置 `scale=False`，在高变基因选择时指定 `batch_key='Sample'`。最终的逐样本 scVelo 分支使用 `min_shared_counts=10`，从高变基因建 30 个主成分和 30 邻居的图，基于邻域矩估计动力学，在可用基因上求速度。论文的 QC 和公开 notebook 所能直接重建的上游操作应分别追溯。[正文 RNA 处理][rna-method] · [联合预处理][rna-prep] · [逐样本 scVelo][scvelo]

ATAC 侧从开放染色质片段经 ArchR、LSI 和峰调用得到 peak matrix，再由 chromVAR 计算 motif 偏离，论文在 LSI 邻域上做平滑。与 RNA 相交后，保留对应 TF 在至少 500 个细胞表达的 motif。一个 TF 如有多个候选，公开 notebook 在细胞间比较其 RNA 与各个 motif 分数的 Pearson 相关并保留最高者。演示起点是已经平滑的 `MotifMatrix_imputed_all_samples.h5ad`；跨训练/留出样本是否共同贡献了它的特定邻居，需另查其上游文件。本仓库中可直接证实的是在后续随机留细胞前构建过群体级特征和 scVelo 邻域。[ATAC 方法][atac-method] · [chromVAR 方法][motif-method] · [预计算矩阵和细胞标识][paired] · [最高相关选择][motif-filter] · [随机拆分][split]

## 两张图中容易合并的计算

模型按细胞学习 \(q(z_x(0)\mid x)\)、\(q(z_y(0)\mid y)\) 和 \(q(t\mid x,y)\)。两个起点的先验均为标准正态。潜起点和积分时长都可随细胞而变，所以即使终点重建准确，也没有直接观测到该细胞沿途的真值。作者发现初态与时间的 KL 强度会改变估计的轨迹平滑性。对训练目标中的方向约束，任取正数 \(a\)，参考速度非零时 \(\cos(a v,v^\*)=\cos(v,v^\*)\)。检验幅度需要已知时间间隔上的实测位移或独立动力学观测。[模型和超参数][model] · [正则权衡][hyper] · [训练实现][loss]

设小批量有 \(B\) 个配对细胞，\(C_x[i,j]\) 为细胞 \(i,j\) 的预测 RNA 速度余弦，\(C_y[i,j]\) 为这两细胞的预测 motif 速度余弦。训练计算 \(B^{-2}\sum_{ij}(C_x[i,j]-C_y[i,j])^2\)。两张矩阵使用共同细胞行序，RNA 基因数和 motif 数可以不同。该项提供群体内的相对方向约束。它对整体旋转等保余弦的变换以及各向量的正比例缩放不敏感，单凭一致性得分无法确定逐细胞的真实速度幅度，也无法证明逐基因与 motif 的调控关系。[正文式 (8)][model] · [代码中的全预测向量与均方差][loss]

`evaluation-sample` 会重采潜起点和潜时间。`evaluate()` 默认重复 100 次，输出速度与状态的均值、标准差；README 的演示取 20 次，训练 notebook 为缩短示例取 5 次。每个细胞导出的 `latent_time_mean/std` 采用 Beta 分布的解析均值和标准差。`evaluation-fixed` 使用起点均值和时间均值。论文的轨迹绘图又是另一项计算，给出 0 到 1 的 101 个网格点、50 次起点抽样及均值的 95% 区间；该区间描述模型内的平均轨迹，个体未来的覆盖率需独立检验。[推断说明][inference] · [抽样实现][sample-infer] · [输出汇总][summary-stats] · [教程对照][demo-eval] · [README 示例][readme-eval] · [轨迹生成方法][traj-method]

正文以 90%/10% 训练/验证拆分、Adam 学习率 \(10^{-3}\)、batch 128 或 256、最多 200 个 epoch 为例。验证损失五轮未改善后学习率乘 0.5，十轮未改善后早停。发布的 `fit()` 将最佳验证权重写入磁盘；`load()` 单独负责恢复。演示从 `fit()` 直接调用 `evaluate()`，所示调用序列没有显式重新载入最佳权重。这里能够核查演示与代码路径，论文图所用执行脚本是否另行载入需靠对应运行记录判定。[论文训练方法][inference] · [权重保存与恢复][selection] · [训练及推断演示][demo-fit]

## 对未知未来的验证设计

| 要验证的主张 | 论文提供的证据 | 在本项目中相应的可检验问题 |
|---|---|---|
| 方向 | S5 在约 2,700 个留出细胞对比预测与 scVelo，双模态和 RNA-only 均值为 0.70 和 0.67。补充文字前称 cosine similarity，后称 mean Pearson correlation，存在指标命名冲突。 | 测试真实群体位移与预测位移的余弦和符号一致率，同时报告覆盖坐标、零向量数和逐独立样本结果。scVelo 一致度保留为代理指标。 |
| 幅度与时间 | 默认速度单位沿模型的潜时间定义。起点和时间均取自细胞快照后验，单个测试细胞的真实跨时位移没有被直接测量。 | 在已知时间跨度的独立起点/终点上比较位移范数比、位移误差和终点 RMSE。与持久性、训练均值位移、同信息直接回归对照。 |
| 重复训练稳定性 | S3 固定 128 个细胞，10 个模型同时变更初始化与训练划分，得到 45 对相关。RNA 速度、motif 速度、潜时间的中位 Pearson 为 0.97、0.94、0.99，变化量的相应速度相关降为 0.52、0.60。 | 固定外部测试集合，分别报告基础预测、相对对照增量和终点误差的跨种子波动，按供体或实验单元汇总。45 个共享模型的相关不提供 45 个独立实验证据。 |
| 状态条件与跨样本 | S4 将 WT14 训练的模型应用到 WT5 的实测 RNA+motif，在相同 WT5 细胞上与 WT5 自拟合模型比较。RNA 速度、motif 速度、潜时间相关分别为 0.83、0.75、0.76。 | 除冻结模型外，冻结预处理参考和特征集，再用新样本的当下状态作预测。比较保留起点、交换匹配起点、仅条件均值三种输入在实测终点上的差别。 |
| 外部功能 | 正文报告独立实验中的细胞表型及验证组 multiome。不同实验读出支持其对应的生物学命题，RNA 速度场的全坐标绝对幅度仍须独立标定。 | 若目标为筛选功能，通过固定候选排名与实测活性或 viability 比较。测试对象的处理后 RNA 仅作结果核验。对照 RNA、真实给药前状态和独立功能终点分别记录来源。 |

补充 S3、S4 和 S5 分别回答“重训会否相似”“邻近生物条件的模型对同样输入预测是否相似”“与速度代理一致多少”。若要回答“仅凭起点能否预测未知终点”，应按实验单位或时间留出，预先冻结由训练数据决定的基因、motif 选择和变换，显式记录预测跨度。测试终点只交给评估函数。可将全部留出终点值或其排列替换后重算预测输入和预测张量，核对其逐元素一致性；当接口使用时间排名时，应另外说明该排名基于哪些部署时可见的细胞。[补充说明 pp. 2–4，S3–S5][sup] · [期刊正文及验证图][paper] · [导出时间的秩变换][time-export]

[paper]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported
[sup]: https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM1_ESM.pdf
[archive]: https://doi.org/10.5281/zenodo.22760121
[tag]: https://github.com/karbalayghareh/DynaVelo/tree/0503dc0673fc206b5f3e1b2f426bb26b65440c16
[atac-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec17
[motif-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec18
[rna-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec19
[velocity-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec21
[genes-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec22
[model]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec23
[hyper]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec24
[traj-method]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec25
[architecture]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec30
[inference]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec31
[dataset]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L35-L79
[weights]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L87-L94
[field]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L141-L170
[time-variant]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L227-L250
[field-choice]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L379-L382
[defaults]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L280-L285
[priors]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L313-L322
[heads]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L324-L377
[enc-forward]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L410-L435
[fixed]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L481-L505
[adjoint]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L16-L21
[solve]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L433-L467
[trajectory]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L641-L679
[decoders]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L344-L351
[jac]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L464-L479
[sample-infer]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L564-L590
[summary-stats]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L951-L998
[time-export]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L981-L998
[loss]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L725-L756
[selection]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L847-L877
[eval]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L883-L941
[paired]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L291-L305
[rna-prep]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L348-L376
[motif-filter]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L1567-L1600
[scvelo]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/preprocessing/joint_rna_motif_analysis.ipynb?plain=1#L4530-L4571
[demo-input]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/examples/DynaVelo_Demo.ipynb?plain=1#L21-L29
[split]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/examples/DynaVelo_Demo.ipynb?plain=1#L132-L142
[demo-eval]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/examples/DynaVelo_Demo.ipynb?plain=1#L190-L202
[demo-fit]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/examples/DynaVelo_Demo.ipynb?plain=1#L158-L202
[readme-eval]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/README.md#L63-L69
