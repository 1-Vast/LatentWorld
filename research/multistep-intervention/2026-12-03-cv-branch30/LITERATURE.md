# 2026 年视觉世界模型与 LatentWorld 的技术关系

围绕一个问题筛选原论文：当同一起点可以接受两个动作，什么约束能让预测保留动作真正引起的差异？以下七篇是与本次设计相关的定向检索，截至 2026 年 12 月 3 日。会议名称和预印本身份分别列明。实验使用 IRIS 与 WM989 的真实处理组。视觉论文提供设计依据，各论文的分数仅适用于其原任务。

| 原始工作 | 原文提出什么 | 本项目怎样采用或取舍 |
|---|---|---|
| Dexterous World Models，CVPR 2026 | 利用已知场景与相机投影预测画面主体，再学习交互导致的残差 | 采用“已有参照＋交互增量”的结构。生物学共同响应需要从训练实验估计，不能借用视觉场景的几何确定性。[CVPR 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_Dexterous_World_Models_CVPR_2026_paper.pdf) |
| Causal-JEPA，ICML 2026 | 遮住对象级隐表示，从其余对象推断被遮对象，使跨对象交互影响预测 | 轮次 21–30 测试训练时屏蔽一个中态坐标。四条 PCA 坐标缺乏视觉对象那样的稳定语义，本试验只检验对信息缺失的稳健性。[会议原文](https://proceedings.mlr.press/v306/nam26c.html) |
| ActSWM，2026 年预印本 | 两个动作序列产生近似相同的未来时，单看预测质量可能漏掉动作不敏感；用转移可区分性和局部动作可恢复性约束滚动预测 | 在同首段真实两臂上估计 RNA 差的方向和幅度。实测两臂接近时，预测差允许接近零。[原文](https://arxiv.org/abs/2607.26712) |
| Sensorimotor World Models，2026 年预印本 | 以逆动力学塑造动作相关的隐表示，在离线视觉控制任务中检验 | 训练侧用 RNA 差回归动作差，将可反推动作的 RNA 方向通过固定读出映回四维转移增量；与普通对比 PCA 同秩比较。这是对逆动力学思想的线性改造。[原文](https://arxiv.org/abs/2606.20104) |
| Learning World Models through Contrastive Identification of Actions，2026 年 11 月预印本 | 在历史条件下抽取可行动作作为候选，用后继隐态辨别真实执行动作 | 最接近的视觉先例。这里有同一首段下两种实际实施动作及两臂 RNA，可以直接评价带符号的实测差。未复现其对比分类目标。[原文](https://arxiv.org/abs/2611.32776) |
| InternVideo-Next，CVPR 2026 | 将编码、预测和解码分开，第二阶段预测已经冻结的目标表征 | 借鉴阶段归因的实验思路。固定输入表示与基因读出条件，单独检验动作响应模块。这次只训练小型转移，未进行视频式大规模预训练。[会议原文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_InternVideo-Next_Towards_World-Understanding_Video_Models_CVPR_2026_paper.html) |
| Traj-LeWM，2026 年预印本 | 排序候选动作序列时，联合终点距离和目标条件下的轨迹代价 | 提供单端点精度可能漏掉路径信息的参照。IRIS 缺独立路径偏好与功能得分，本次没有训练偏好头。[原文](https://arxiv.org/abs/2608.14125) |

## 已有生信方法限定的新意

CPA 已将基础细胞状态与扰动、协变量表征组合。IRIS 原研究利用实测组合信号图谱推断信号活动和历史。本项目此前也已有“预测中态 × 后续动作”的低秩交互及训练支持约束，因而分支预测、低秩化和动作分解均有明确先例。此次新增部分是把真实 RNA 分支可支持的方向投回现有转移增量，并检验能否在跨研究时单独迁移依赖中态的部分。本轮比较支持保留可替换的校准接口，逆动作投影的特殊价值仍需独立数据。[CPA](https://doi.org/10.15252/msb.202211517) · [IRIS](https://www.nature.com/articles/s41592-026-03213-8) · [项目此前的交互层](../../historical-versions/v5/2026-12-03-tensor20/tensor/REPORT.md)

使用零差、共同响应与直接岭基线也有外部方法学依据。遗传扰动任务的独立评估表明，深度模型常被简单线性基线追平；该论文评测的对象与这里的序贯信号扰动不同。[Ahlmann-Eltze 等，Nature Methods](https://www.nature.com/articles/s41592-025-02772-6)
