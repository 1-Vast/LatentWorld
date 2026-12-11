# 先例、两份建议稿与本次设计

| 先例 | 作者实际约束的对象 | 本次采纳及检验边界 |
|---|---|---|
| Celcomen，Nature Communications 2026 | 在空间表达模型中，使用细胞内及真实邻接细胞之间的二阶统计量约束模型。参数辨识及因果解释有各自的模型和观测假设。 | 把每项限制对应到可观察对象。独立重复的同层级响应约束可重复方向，匹配的后续双分支约束用途。解离培养缺少邻接时不用空间统计量；项目中的方向表示预测关联。[论文](https://www.nature.com/articles/s41467-026-69856-5) |
| DynaVelo，Nature Biotechnology 2026 | RNA 和 motif 的快照分别推断潜在起点，二者共同推断相对时间，共享非线性向量场积分生成轨迹。解码器的 Jacobian 将潜速度变成两种测量空间的速度，用方向或一致性代理监督。 | 保留非线性 encoder 和共享时间/动作推进。有限间隔的培养快照直接检验解码位移和真正的两臂差；不把快照差除以时间冒充瞬时速度。起点相位由有时间参照的训练数据监督，实际暴露由协议给出。未把另一篇论文的 ODE 与药物指标直接排名。[原文](https://www.nature.com/articles/s41587-026-03348-1) · [固定源码逐项核查](../../../time-and-dynamics/2026-12-02-joint-dynamics/literature/DYNAVELO.md) |
| I-JEPA，CVPR 2023；DreamerV3，Nature 2025 | 前者使预测器在教师嵌入空间预测被遮住的区域；后者把带观测的后验与从历史推进的隐状态用于不同训练环节。 | 项目原生掩码与 EMA 目标已经存在。真实中态是训练监督和重启对照；部署时的预测中态不得读本次真实中态。另比较对一组前推中态取期望的分支读出。[I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html) · [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) |
| Deep Bisimulation for Control，ICLR 2021；MuZero，Nature 2020 | 用行为后果或规划所需奖励、策略、价值来组织潜状态。 | 本研究只把可观测且匹配的动作对纳入效果差，直接监督残差及分支。没有独立序贯奖励的单药终点用监督适配。局部度量依赖动作、时距与终点，不能由一种共同距离代替所有实验。[DBC](https://arxiv.org/abs/2006.10742) · [MuZero](https://www.nature.com/articles/s41586-020-03051-4) |
| (How) Do Language Models Track State?，ICML 2025；VideoWorld 2，CVPR 2026 | 前者用可验证的置换组合区分状态追踪方式，后者在视频中研究动态表征与外观信息的区分。 | 用显式系数合成和保留源状态的置换，区分“终点拟合相同”和“后续动作依赖正确的中间更新”。培养板的总体均值具有一种重要的置换不变性，需检验置换能否改变被评分的统计量。[ICML 论文](https://proceedings.mlr.press/v267/li25r.html) · [CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Ren_VideoWorld_2_Learning_Transferable_Knowledge_from_Real-world_Videos_CVPR_2026_paper.html) |
| Wei 等，Nature Methods，scPerturBench | 比较多种方法在未见细胞背景和扰动下的单细胞响应，并提供数据、逐条件指标和作者实现。 | 复用正式文件和论文代码，在相同留出背景上比较表达变化相关与表达误差。比较时单列论文逐条件表、作者代码复跑和项目共同响应。药物面板的末时点只检验单步。[原文](https://www.nature.com/articles/s41592-025-02980-0) · [作者复现资料](https://bm2-lab.github.io/scPerturBench-reproducibility/) |

两份粘贴材料为本次设计建议。第一份提出用动作差 Jacobian、首段可预测性及重复性监督中态，并核对直接基线与中态错换。第二份提出任务相关中态、受控双线性算子、有域约束的神经 ODE、正交非线性残差。基于实测数据，优先执行了第一条和可显式合成的低复杂度算子对照。非负生产—降解形式要求对应变量和单位具有生物学意义；当前药物测试的标准化 RNA 和低秩坐标里可出现负数。基础模型保留固定计算程序和观测空间检验。在本轮有限时间点上，没有为每个基因拟合可识别的生成率和降解率。

这些技术与现有结果监督、低秩回归、测量误差校正及训练内收缩有明确联系。本轮贡献按实证检验、可执行的准入判据及其反例计；没有据此提出跨系统通用的因果机制或首创性主张。[数学推导和检验](MATH.md)
