# 两条候选机制的先例、可辨识性与归因

2026-12-04。研究问题分别是从独立培养的起点 RNA 预测真实 48 小时表达，以及从首段预测位移读取能改变第二动作选择的培养特异药效。本文依据两份冻结协议定向核对原文。下述等价性是对本项目公式的推导。外部论文中的表现没有用作本项目实测基线。[转移协议](../transport/PROTOCOL.md) · [功能协议](../readout/PROTOCOL.md) · [前次方法审查](../../../release-and-validation/2026-12-04-core-validation/evidence/model-lineage.md)

## 三时点参考曲线和起始相位

**最接近的先例是纵向轨迹的空间偏移与时间平移。** SITAR 在共有生长曲线上给每个个体估计幅度、时序和速率差。Schiratti 等进一步明确让个体的空间偏移正交于初始轨迹切向，并用另一个随机效应表示时间平移。两者以重复测量拟合个体效应。本轮从一次基因表达向量估计局部相位，把来自三个计划时点的曲率用于两个固定时段，在留出研究的实测 RNA 上评分。单次观测无法独立区分真正的时间平移与沿同方向的表达批差，模型用投影和正则化作出分解。[SITAR 作者论文](https://pubmed.ncbi.nlm.nih.gov/20647267/) · [Schiratti 等，模型 §§2.2–2.3](https://jmlr.csail.mit.edu/papers/volume18/17-197/17-197.pdf)

**什么时候两步与直达完全相同？** 时间单位取一天，设参考曲线为向量二次式 $q(t)$，观测偏差为 $d=x_0-q(0)$，从起点估计的相位为 $u$。前六轮中的同一 $u$ 可跨基因共享或局部估计；相位一旦固定，两个预测更新中的切向差相加等于 $q'(2)-q'(0)$。最终预测可直接写为 $q(2)+c d+\lambda u\odot(q'(2)-q'(0))$。此外，任何二次函数都满足 $q(t+u)-q(u)=q(t)-q(0)+u(q'(t)-q'(0))$，按基因取值时恒等式同样成立。若取得优势，归因对象是经三时点训练的幅度与曲率约束。已公开的项目外折只有三个等间隔时点，不能据此确定曲率、滞后或相位是生物机制。第七轮通过新中态重估相位，可专门检验是否超过保留起点相位的直达等价式。重新估计仍是从起点可计算的映射，结果只能说明有限数据与给定对照下的表示价值。[冻结规则及相位消融](../transport/PROTOCOL.md)

| 比较对象 | 原文已包含的操作 | 本研究可检验的剩余差异 |
|---|---|---|
| LuPTS | 训练时有中间观测，测试时仅从起点预测；作者提供平稳与非平稳线性模型实现。 | 使用随训练曲线形状变化的时间切向，比较相同中间标签预算的普通两段回归。[AISTATS 论文](https://proceedings.mlr.press/v151/k-a-karlsson22a.html) · [两种估计器源码](https://raw.githubusercontent.com/RickardKarl/LearningUsingPrivilegedTimeSeries/main/src/model/lupts.py) |
| 正则化多任务与联合动力系统估计 | Evgeniou 与 Pontil 用共同项加任务特异项及耦合正则；联合动力系统估计也可在多个转移矩阵间共享基矩阵。独立和共享转移之间有现成的连续对照。 | 各阶段单独估计、完全共享、共同加分阶段残差在相同划分上比较。两阶段同一二次精度项同时约束参数时，差异收缩有标准统计解释。[正则化多任务模型](https://aima.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/evgeniou%2Bpontil-2004.pdf) · [联合动力系统辨识](https://escholarship.org/uc/item/3332g1qt) |
| EDMD／Koopman | 用时间配对的观测函数估计一个线性推进算子，适用于给定的观测函数空间和动力学假设。 | 本候选直接使用 RNA 参考切向与曲率，尚未证明存在封闭的特征空间或通用于其他时距的算子。[Williams 等](https://collaborate.princeton.edu/en/publications/a-datadriven-approximation-of-the-koopman-operator-extending-dyna/) |

有判别力的对照包括携带原始偏差、删除中间曲率、打乱曲率与基因对应、同一模型的解析端点及重新估计相位。若改了基因匹配或动态基因筛选，需在同一新推断基因集重新拟合两步和直达。原计划的两项 SGBS 研究共享细胞背景，其中一项的起点文件与元数据冲突，按事前增补方案只作敏感性检验，另选一项人骨髓间充质细胞成脂队列。每项只有一条研究平均轨迹，基因数量不能用作跨研究样本量。[外测方案](../external/PROTOCOL.md) · [补充决定](../external/SAMPLE-AUDIT.md)

## 从可靠的训练培养对读取药效菜单

**最接近的先例来自两种不同操作。** PADRE 在成对样本上学目标差，用多个已知锚点汇总新样本的预测。HodgeRank 则将可能循环不一致的两两比较投影成一个全局评分向量，允许各条边权重不同。本轮先对相同协议的两条训练培养取首段位移差，估计查询沿此方向的位置。每个药对可以按本培养对在不同技术重复中的实测交互一致性选取不同证据，然后将所有预测药对差还原成相容菜单。这项组合可在同信息验证下比较，配对学习和加权图投影各自都有明确先例。[PADRE 作者全文](https://wenhao-gao.github.io/assets/publications/2021_PADRE_JCIM/paper.pdf) · [HodgeRank 式 7 与 §5.1](https://www.stat.uchicago.edu/~lekheng/meetings/mathofranking/ref/jiang-lim-yao-ye.pdf)

**何时恢复一致药效不会改变首选？** 记 $B$ 是从逐药效用到两两差的关联矩阵，$v_p$ 是一对训练培养的逐药效用差，$t_p$ 是查询沿该培养对位移方向的坐标。若对培养对的归一化权重 $a_p$ 与药对无关，则预测的所有边可写成 $e=\sum_p a_p t_p Bv_p=B\sum_p a_p t_p v_p$。所有边本身已经彼此相容。对于完整菜单和任意正的图边权重，最小二乘恢复的逐药效用仅差一个共同常数，首选相同。R11–15 的候选只有在不同药对实际依赖不同培养对、且改变训练来源以外的药物相对排序时，才可能把收益归给所提规则。若仅一对训练培养有权重，其归一化权重会消掉该对绝对可靠度，需查实际各组输出。约束可直接用代码核验。[逐轮规则与权重置换](../readout/PROTOCOL.md)

| 比较对象 | 重合的部分 | 与本案的差异与判别 |
|---|---|---|
| CorrCA 与重复测量 | CorrCA 从重复间及重复内协方差中求使多维观测可重复的方向。 | 本轮为每个培养对、药对估计标量可靠度，分子取不同技术读数的差值乘积。截断和限幅有意引入偏差，不能按无偏的噪声校正解释。等权与保持权重分布的药对置换可以判断重复信息是否特殊。[CorrCA 模型与推导](https://arxiv.org/pdf/1801.08881) |
| 多任务药敏与个体排序 | 多任务药敏模型共享表征或跨药关系；KRL 的训练目标面向每个细胞背景的完整药单排序，采用 NDCG 的凸上界。 | 本轮要求相同首段后，两个独立培养在固定剂量的同一药单上需要相反的下一动作，且预测的中态归属必须有用。[多任务药敏模型](https://academic.oup.com/bioinformatics/article/30/17/i556/200902) · [KRL §§2–3](https://academic.oup.com/bioinformatics/article-pdf/34/16/2808/25441879/bty132.pdf) |
| SPO 与 SequenTx | SPO 把模型诱导决策的实际效用损失作为评价对象，并给出训练代理损失。SequenTx 将表达状态转移和功能读出用于序贯给药设计。 | 本轮实际训练规则用培养对与药对的重复支持，对未来群体给出相对效用；仅在训练内选择幅度使用完整菜单遗憾。实测中态重启和错换预测位移有助于区分后段读出与首段信息。SequenTx 的不同药单、实验和计分未直接用于比较。[SPO 原文](https://arxiv.org/pdf/1710.08005) · [SequenTx 作者仓库](https://github.com/bm2-lab/SequenTx) |

技术读数间一致只表明该培养在当次筛查的重复性，不能排除共同实验误差，亦不能证明独立培养可复现。完整菜单遗憾、跨培养药效差、真实改选次数和改选时是否获益宜同时报告。由起点与协议确定性推演的两个相同输入必得相同中态，完整药单虽可改进，贡献未必来自群体特异位移。第 15 轮与等权、真实权重置换、同预算强直达、跳过和错换的结果共同决定归因。[已有真实功能菜单与可达性结果](../../../release-and-validation/2026-12-04-core-validation/predictive/REPORT.md)

对照代码另有两个口径。图上使用按两个节点权重乘积定义的正边权，完整图的加权最小二乘允许闭式解。若边分数矩阵为反对称的 $E$，节点权重为 $p$ 且和为 1，则 $Ep$ 解加权最小二乘至多差一个共同常数，代码正是对 $Ep$ 做均值中心化。新方案的可达性枚举针对每个查询沿一个给定修正向量，仅允许调整幅度 $0$ 至 $4$。上轮诊断则能在所有候选位移字典的概率单纯形内任意选点。二者覆盖的预测集合不同，直接相减两轮的可达药物数量没有明确的模型解释。[功能运算](../readout/edge_readout.py) · [本轮可达域实现](../readout/run.py) · [前轮全字典可达域实现](../../../release-and-validation/2026-12-04-core-validation/predictive/verify.py)

## 检索边界

先核读前次 LuPTS、StageClock、可达性、重复距离与真实功能读出记录，再按冻结公式定向查找。检索词组覆盖 shared task-specific transition／regularized multitask／LuPTS、amplitude-phase orthogonal tangent time shift／SITAR／multivariate disease progression、repeat reliability／CorrCA、drug ranking／HodgeRank／pairwise difference regression、2025–2026 sequential drug response。实际核读 Schiratti 的模型与正交假设、HodgeRank 的加权空间与投影、KRL 的目标、PADRE 的输入和汇总、CorrCA 的方向目标、SPO 与 LuPTS 的原文和 LuPTS 源码。SITAR 依据作者摘要，EDMD 与联合辨识依据作者所在机构资料，SequenTx 依据既有核查和本次作者仓库。这里未复跑外部作者的训练，也未开展覆盖所有数据库的优先权检索。这些原文足以排除将各个已知构件单独宣称为全新方法；实测结果决定本项目具体组合的增量价值。
