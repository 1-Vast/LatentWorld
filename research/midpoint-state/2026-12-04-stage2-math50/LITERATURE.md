# 对 Stage 2 有用的先例

2026-12-04 定向检索。问题是如何从同一历史下的实测动作差监督隐状态，怎样把分布评分与动作选择损失分开。查过的关键词包括 planning-sufficient representation、latent world model action planning、heterogeneous treatment effects、dynamic treatment regimes、Dirichlet multinomial single-cell compositions、pairwise preference reward。根据原论文、作者与正式会议页面核对；本轮没有复训视觉、强化学习或偏好模型。下表中的联系是对本项目的设计推论，原论文的任务和成绩均不充当细胞基线。

| 一手研究 | 可借鉴之处 | 本轮落点与边界 |
|---|---|---|
| Kim 等，Planning in 8 Tokens，CVPR 2026，核对正文和补充方法 | 将可供规划的状态信息压入很少的视觉 token，补充材料讨论保留任务相关动作信息的充分性 | 把“足够”的对象明确为同源动作差和功能损失，比较压缩起点、全维岭与共同预测。没有证据支持照搬八个 token 或离散词表。[论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_Planning_in_8_Tokens_A_Compact_Discrete_Tokenizer_for_Latent_CVPR_2026_paper.pdf) · [补充方法](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Kim_Planning_in_8_CVPR_2026_supplemental.pdf) |
| Hafner 等，DreamerV3，Nature 2025；Hansen 等，TD-MPC2，ICLR 2024 | DreamerV3 让预测状态服务于奖励与价值；TD-MPC2 在紧凑的任务表示中学习动态和规划 | 在本项目用测得的第二动作功能读出计分，区分想象中态与实测中态。历史细胞实验通常缺少探索采样、密集回报与可重置环境，本文不从拟合出的奖励当作真实结局。[DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) · [TD-MPC2](https://arxiv.org/abs/2310.16828) |
| Rafailov 等，DPO，NeurIPS 2023 | 偏好对约束的是相对奖励，给同一上下文加动作无关偏移无法用排序辨识 | 解释为何将相对动作效用中心化，同时保留绝对状态读出。生物数据有连续效用差，丢掉大小只学习胜负会丢失选错的代价。这里未训练语言模型偏好目标。[论文](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) |
| Nie 与 Wager，Quasi-oracle estimation of heterogeneous treatment effects，Biometrika；Murphy，Optimal dynamic treatment regimes，JRSS B | 前者将异质效应与干扰部分分开，后者把多阶段规则按决策时的历史定义 | 用真实配对差剔除起点主效应，允许偏离共同响应的修正缩到零；缺少同首段下交叉分流时明确不可识别的策略。[Nie 与 Wager](https://arxiv.org/abs/1712.04912) · [Murphy](https://doi.org/10.1111/1467-9868.00389) |
| Büttner 等，scCODA，Nature Communications 2021；CellTag-multi，Nature Biotechnology | 前者为组成计数建立联合统计模型，后者用同源姐妹跨时间、跨模态连接早期细胞与后代 | 对冻结 RNA 均值分别叠加多项与过度离散计数层；ATAC 只在同克隆姐妹匹配层面预测折外残差。本文的结果不属于原作者实验。[scCODA](https://www.nature.com/articles/s41467-021-27150-6) · [CellTag-multi](https://www.nature.com/articles/s41587-023-01931-4) |

共同项加收缩、任务充分表示、成对效用和过度离散计数各有明确先例。本轮的研究贡献是把它们放到可分别否证的第二动作评估中，实测哪里有信息、哪里只改善分布或效用幅度、哪里真正改变最优选择。现有功能结果未支持把这组设计宣称为新的通用选药机制。
