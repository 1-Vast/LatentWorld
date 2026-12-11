# DiffusionOT 原文与公开实现核查

核查对象为 Liu、Zhou、Nie 与 Li 的 *Learning stochastic dynamics and cell-fate landscapes from single-cell snapshots via optimal transport*，Science Advances 12(37), eaeb4205。方法与统计证据经两位 GPT-6.2 Astra MAX 工作者独立研读，并与主线复算交叉核对。以下记录针对 LatentWorld 共享状态和自然分化，未复刻作者所有应用。 [正式文章](https://doi.org/10.1126/sciadv.aeb4205) · [正文开放版本](https://pmc.ncbi.nlm.nih.gov/articles/PMC13557085/) · [35 页补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC13557085.1/sciadv.aeb4205_sm.pdf)

## 论文中的随机过程和训练定义

- 正文式 1、9–14 把 $v$ 定义为 Itô 漂移，随机振幅是 $\sqrt{2d}$，$d$ 是常数标量、各向同性。归一分布的分数 $s=\nabla\log p$ 和未归一密度的分数 $\nabla\log\mu$ 在同一时间相同。概率流的速度 $V=v-ds$ 满足同一群体连续方程，另有净增长 $g$。景观是 $-\log p$，依赖所选坐标和参考测度。 [正文式 1、9–14](https://pmc.ncbi.nlm.nih.gov/articles/PMC13557085/)
- 正文式 18–22 在可测的锚点之间组合了正则化非平衡运输代价、分数匹配、相邻及跨较长区间的密度重构。代码先预训练分数，再预训练速度与增长，之后做联合拟合。三者是函数头，扩散系数通过单独的规则更新。当前 Jerber 原型只拟合投影均值和离散度，它借用了分布动力学思想，未实现原论文完整损失。 [补充 S5](https://pmc-oa-opendata.s3.amazonaws.com/PMC13557085.1/sciadv.aeb4205_sm.pdf#page=10) · [公开训练代码](https://github.com/liujuntan/DiffusionOT/blob/bb3c5bd0c18066e90929961e92b79ffd9abb5e86/training.py#L86-L176)
- 公开实现固定在 GitHub 提交 `bb3c5bd0c18066e90929961e92b79ffd9abb5e86`。其扩散更新用确定性 Dopri5 对拟合模型生成曲线，再统计相邻增量平方除以 $2\Delta t$。固定光滑生成场时，$\Delta z=V\Delta t+O(\Delta t^2)$，该量随步长缩小趋零。这个论证适用于固定确定性路径上的估计器。它把拟合速度、网格和有效扩散联系起来，无法独立测量真实细胞的布朗二次变差。补充表 S1 的初始化为 0.001，模拟真值检验见 S21。 [估计实现](https://github.com/liujuntan/DiffusionOT/blob/bb3c5bd0c18066e90929961e92b79ffd9abb5e86/utility.py#L379-L417) · [补充表与模拟](https://pmc-oa-opendata.s3.amazonaws.com/PMC13557085.1/sciadv.aeb4205_sm.pdf#page=13)
- 相应的密度损失用各时点进入文件的细胞数之比缩放。若细胞数由固定抽样、捕获效率或测序深度决定，只能学习群体比例。将 $g$ 加任意时间函数都不改变归一分布方程的结果。区分净增长和绝对生灭，应另需总活细胞数或经标定的采样率。 [密度缩放实现](https://github.com/liujuntan/DiffusionOT/blob/bb3c5bd0c18066e90929961e92b79ffd9abb5e86/utility.py#L532-L554)

## 证据支持的结论

论文对漂移、轨迹及群体比例与真值的定量比较主要用两基因模拟。真实应用展示阶段、组织和发育路径的合理性。小鼠造血图中的命运比例是由生成轨迹加随机森林判型得到。补充所示分类 PR/ROC 验证的是用于判型的分类器，不能替代整条码留出上逐克隆的真实后续命运评分。论文引用的肺癌 EMT 来源用 TGF-β 条件下的单细胞质谱流式蛋白数据，不能把所有示例都视为 RNA 或未干预自然演化。作者公开入口采用全时点拟合。小鼠 AE 的随机行验证评估重建，和留出独立培养、未来时间或动作分支的预测评估不同。 [模拟与真值，补充 S4](https://pmc-oa-opendata.s3.amazonaws.com/PMC13557085.1/sciadv.aeb4205_sm.pdf#page=8) · [造血分类，补充 S12–S13](https://pmc-oa-opendata.s3.amazonaws.com/PMC13557085.1/sciadv.aeb4205_sm.pdf#page=25) · [EMT 数据原研究](https://www.nature.com/articles/s41467-019-13441-6) · [训练入口](https://github.com/liujuntan/DiffusionOT/blob/bb3c5bd0c18066e90929961e92b79ffd9abb5e86/training.py#L24-L48)

可辨识性依赖模型类。线性加性扩散的部分可辨识定理，或连续时间边际、时齐势漂移及常系数等更强前提下的结果，不能覆盖任意时变的神经漂移和未知增殖场。原文与公开实现还有需单独核验的轨迹读出规范。以其式 14 的前向 Itô 漂移为约定，且 $g=0$ 时，以反向时间增长参数写，反向 SDE 漂移为 $-v+2d\nabla\log p$。确定性反向概率流是 $-V$。移植前先统一公式与实现使用的速度，群体前向结果不依赖反向祖先模拟复现。 [不配对快照的可辨识限制](https://doi.org/10.1073/pnas.1714723115) · [受限扩散模型结果](https://proceedings.mlr.press/v300/guan26a.html) · [公开轨迹读出实现](https://github.com/liujuntan/DiffusionOT/blob/bb3c5bd0c18066e90929961e92b79ffd9abb5e86/utility.py#L1452-L1456)

## 最接近的现有方法及尚余问题

| 方法 | 与当前判据的关系 |
|---|---|
| [TIGON](https://www.nature.com/articles/s42256-023-00763-w) | 非平衡动态 OT 已处理共享速度与群体质量变化，可做无显式扩散的近邻对照。 |
| [DeepRUOT](https://proceedings.iclr.cc/paper_files/paper/2025/hash/32b8a612105de5c22db337b774ce7b61-Abstract-Conference.html) | 拟合快照的随机和非平衡动力学，概率流与 Fisher 正则化是直接先例。 |
| [CellOT](https://www.nature.com/articles/s41592-023-01969-x) | 无配对真实干预分布的强单段直接对照。 |
| [PRESCIENT](https://doi.org/10.1038/s41467-021-23518-w) | 在造血真实克隆上验证祖源与后代偏向，有带同一划分重跑的价值。原文的后代类别、增长信息与项目当前的五类双臂误差口径不一。 |
| [Meta Flow Matching](https://openreview.net/pdf?id=ndIum4ByTU) 和 [WFR-MFM](https://proceedings.mlr.press/v306/wang26ig.html) | 从初始群体条件化和非平衡推进已有相关先例。应在同输入、同日程、同读出和同真实测量下比较。 |
| [预测状态表示](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) 和 [LARRY](https://doi.org/10.1126/science.aaw3381) | 分别提供有限未来测试的状态语义与独立祖源链接的验证思路。后者还显示转录组可能缺失可复用的早期命运信息。 |

本次为有界定向核验，查了原论文、补充、公开实现、最接近的概率流和无配对分布方法。未覆盖所有引用论文，也未重训作者的端到端运行。LatentWorld 若要形成独立方法贡献，须在联合真实时间、完整前史和不同后续计划的留出上证明预测中态的独立增益。学习时间点边际或使用分数场本身已有直接先例。
