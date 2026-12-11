# DynaVelo 的五轮核验

作者发布的三份细胞潜时间表精确覆盖各自的等距秩。把 CtcfWT29 中接近中位数的同一细胞放入按原顺序截取的前约 75% 子集，重排结果从 **0.49993** 变为 **0.66667**。这区分了可用于描述队列内进展的百分位和可用于推演的时间跨度。若要把预测结果留到下一步，优先检验当前联合潜状态及其不确定性在指定条件和时钟下能否续推，并用同输入的直接终点预测作对照。 [作者时间表][tables] · [时间导出][time-export]

## 五轮证据与诊断

| 轮次 | 正文、补充或代码证据 | 本轮检查及判断 |
|---|---|---|
| 1. 静态 RNA 与 motif 配对识别什么 | Fig. 1 与 Methods 用同细胞 RNA 和 chromVAR motif 可及性拟合联合状态，并以部分 RNA 坐标的 scVelo 方向和跨模态速度一致性约束动力学。补充 S5 比较双模态和 RNA-only 模型与 scVelo 的一致度，未提供同一细胞的连续实测位移。 [正文 Fig. 1][fig1] · [补充 S5][supplement] | 一个 64 点均匀环面，两种转移的联合快照总变差距离为 **0**，第一通道的下一步完全相同，第二通道的逐点下一步一致率为 **0%**。配对给出共变结构，局部方向参考和约束用来缩小解集合。第二模态的真实未来需要独立验证。 |
| 2. 细胞潜进展、导出秩与采样时钟 | 编码器从当前两种观测预测 Beta 时间参数。导出保留后验均值和标准差，并另用百分位定义 `latent_time`。S2 依据已知细胞阶段比较顺序，S4 比较两个模型在同一组实测快照上的时间估计。 [时间编码][time-encoder] · [时间导出][time-export] · [补充 S2、S4][supplement] | 三个作者表共 **18,570** 行，分别逐个匹配 `i/(n−1)`，最大残差 **0**。相同单元的原排序固定，改评价队列即可改变其百分位。实验小时若已知，应作为不同字段使用，通过独立的时间间隔或实测中间点检验与潜进展的关系。 |
| 3. 条件共享向量场与直接终点映射 | 默认 **同一已拟合模型** 的各细胞共享 $F(z)$，两支速度都读联合状态。原论文按样本或基因型拟合，补充 S4 的跨样本试验限定同生物条件。源码的时变版本可读 $t,z$。把条件 $c$ 显式输入统一的 $F(z,c)$ 是项目拟议架构。 [向量场][field] · [时变版本][field-time] · [训练方法][training] · [补充 S4][supplement] | 两个自治旋转场的角频率为 $1$ 和 $1+2\pi$。两者在时长 1 的终点距离约 **$1.57\times10^{-16}$**，时长 0.5 时相距 **2**。固定终点评分只支持该时长的预测。要检验共享场多提供了什么，用同条件、同信息和同划分比较直接终点头，并评分留出的中间时长或状态续推。 |
| 4. 解码 Jacobian 与动态 GRN 敏感度 | 解码器 Jacobian $Dg(z)$ 把潜在导数投影为观测速度。Methods 式 (14)–(16) 的动态 GRN 量是 $D_q V(q)$，即完整模型输出速度对观察输入 $q=(x,y)$ 的局部响应。公开调用使用确定性后验并再次执行前向，因此潜起点和潜时间都会依输入变化。 [投影实现][decoder] · [响应实现][sensitivity] · [确定性调用][call] · [式 (14)–(16)][grn] | 一维例中，$Dg=1.64872$，固定时间的输入到速度导数为 **5.43656**，重新推断时间所得导数为 **8.15485**。单侧差商在 `1e-4` 时为 **8.15675**，在 `0.1` 时为 **10.31343**。应明确固定哪些量、报告差商步长，并检验导数在数据支持邻域内的稳定性。这个模型响应量的因果解释需要相应证据。 |
| 5. 预测状态何时能继续使用 | 评估接口分别导出 `z0_mean`、当前 `z_mean` 和重建读出。论文生成接口读取选定的终末细胞观测、采样其潜起点，再从零积分。补充 S4 对 WT5 的结果比较的是以同一批已观测 WT5 快照为输入的两组模型预测，RNA 速度、motif 速度、潜时间的相关分别为 **0.83、0.75、0.76**。 [导出字段][state-export] · [轨迹生成][trajectory] · [补充 S4][supplement] | 同一读出 $q=0$ 下，两个隐状态在两步后分别给出 **−2、+2**。保留全状态，分段和连续积分差为 **0**。只留 $q=0$ 时最优点预测为 0、MSE 为 **4**。把潜状态分布压为均值点仍可得 0，却会把未来方差从 **4** 压成 **0**。续推要区分点预测、分布预测和模型内部积分一致性。 |

## 作者拟合时间表的复算

下载和解析的是固定提交中的原始字节。这三个文件扩展名为 CSV，实际按制表符分隔，只有细胞标识和 `latent_time`。对每个样本按时间排序，检查每个值与其理论秩。再保留从第 0 名到 `floor(3(n−1)/4)` 名的细胞，重新计算原近中位细胞的归一化秩。这个子集试验使用作者已有顺序，未重新训练或重新估计该细胞的 Beta 后验。 [固定版数据目录][tables] · [导出排序实现][time-export]

| 作者样本 | 细胞数 | 不同秩数 | 等距网格最大残差 | 子集数 | 同一细胞的全表秩 → 子集秩 |
|---|---:|---:|---:|---:|---:|
| CtcfWT29 | 7,166 | 7,166 | 0 | 5,374 | 0.499930 → 0.666667 |
| Arid1aHetM3 | 6,716 | 6,716 | 0 | 5,037 | 0.499926 → 0.666600 |
| CtcfHet30 | 4,688 | 4,688 | 0 | 3,516 | 0.499893 → 0.666572 |

补充 S3 固定 128 个细胞，比较 10 个模型之间的 45 对相关。四类响应 Jacobian 的中位 Pearson 相关为 **0.68、0.69、0.60、0.55**，作者为该项分析使用 **0.1** 的差商步长。正文和公开接口默认 **$10^{-4}$**。这 45 对共享模型，度量重训一致性。该统计不能用作默认步长的稳定性结果，也没有提供独立真实导数。 [补充说明第 2 页][supplement] · [正文式 (16)][grn] · [源码默认步长][sensitivity]

## 用于项目判断的两条推导

设 $E(q)$ 为从当前观测推断的潜起点，$\tau(q)$ 为积分时长，$z(q)=\Phi^{F}_{\tau(q)}(E(q))$ 为当前潜状态。自治场给出 $V(q)=Dg(z(q))F(z(q))$。在光滑点，$D_qV$ 经 $D_qz$ 传递，$D_qz$ 同时包含起点路径与 $F(z)D_q\tau$ 的时间路径。这个时间项在自治场下也存在。算例用 $E(q)=q,\tau(q)=q,\dot z=z,g(z)=z^2$ 展示它。DynaVelo 的线性 motif 解码提供一个有用的代码对照，解码矩阵本身固定，但全模型的 motif 速度敏感度可随细胞状态变化。RNA 解码器的 ReLU 还会使活跃读出坐标随状态切换。 [后验、求解与解码][time-encoder] · [解码器][decoder-architecture] · [响应实现][sensitivity]

在固定条件、共享时标和完整确定性状态下，自治 ODE 满足 $\Phi_{u+v}=\Phi_v\circ\Phi_u$。对时变场或中途变化的已知条件，应保留时钟和期间的条件路径。若复用的是观测读出、经过压缩的状态或预测分布，项目可在留出样本的同一后段比较三条预测路径。分别用预测中间状态直接续推、实测中间状态重新编码续推，以及由起始观测直接预测末端。前两项使用同一后段预测器，后者匹配部署时起始信息。终点误差增幅衡量中间预测状态的实用性，概率预测另外检查覆盖率和分布误差。两段模型积分相等只验证实现与状态定义，真实续推还须与留出的末段观测核对。

## 复现

`python -B check.py` 使用 Python 标准库，联网读取固定提交的三个作者时间表，核对 SHA-256 后打印五轮检查的 JSON。第 2 轮使用作者真实拟合产物，其余四轮为定义清楚的数学系统，未使用生物样本进行训练。作者 figshare 页面描述的是预处理输入 AnnData，公开时间表不足以追溯每一行对应的检查点、Beta 后验或单细胞实测未来。 [复算脚本](check.py) · [运行结果](results.json) · [发布输入数据][figshare] · [此前架构核验](../../../time-and-dynamics/2026-12-02-joint-dynamics/literature/DYNAVELO.md) · [此前部分方向实验](../../../state-prediction/2026-12-01-partial-observation/dynavelo/REPORT.md)

[fig1]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Fig1
[grn]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec26
[training]: https://www.nature.com/articles/s41587-026-03348-1?error=cookies_not_supported#Sec31
[supplement]: https://static-content.springer.com/esm/art:10.1038%2Fs41587-026-03348-1/MediaObjects/41587_2026_3348_MOESM1_ESM.pdf
[tables]: https://github.com/karbalayghareh/DynaVelo/tree/0503dc0673fc206b5f3e1b2f426bb26b65440c16/files
[figshare]: https://doi.org/10.6084/m9.figshare.29169602
[time-export]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L980-L998
[time-encoder]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L481-L523
[field]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L141-L170
[field-time]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L227-L250
[decoder]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L544-L562
[decoder-architecture]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L344-L351
[sensitivity]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L1031-L1089
[call]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/README.md#L79-L85
[state-export]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L999-L1028
[trajectory]: https://github.com/karbalayghareh/DynaVelo/blob/0503dc0673fc206b5f3e1b2f426bb26b65440c16/dynavelo/models.py#L641-L679
