# 独立两臂验证的数据覆盖

| 队列 | 已核验可评价 | 仍缺的观测 |
|---|---|---|
| LARRY Experiment 3 | 同一克隆的共同早期 RNA 和 G-CSF、M-CSF 两臂命运。在相同 44 个克隆上已完成训练侧编码与扩散对照 | 当前使用已研究的一个实验面板，外折克隆不等于外部母培养 |
| cHSPCTrack | 实验 7、8 的 229 个孔用于两波续推。另用实验 4–6 的 99 个三波孔整批轮流留出检验真实两段续推，其中 79 孔可拆分中点观测。[三波结果](CHSPC_TWO_STEP_RESULTS.md) | 每孔单一介质，没有同一克隆在两个后缀下的配对真值 |
| GSE253739 | 真实 WM989 处理切点和两段动作。可查共同母池的基线 gDNA、处理间 gDNA/RNA及晚期 gDNA/RNA。晚期时钟对齐后为八条路线。[实验时间与取样](../../second-action-decisions/2026-12-04-second-core/decision-time/barcodes/SOURCE.md) | 基线仅有 gDNA，三段均可测的是条码组成。完整动作菜单只有一个共同母培养，克隆数不能替代独立培养重复。[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11003565/) |
| GSE291678 / GSE291679 | 直接读取作者发布的 RNA 单细胞档案，仅以单条码组统计。全部文库中有 **2 个**克隆同时出现在处理前、250 和 400 nM 后期 RNA 内，且三类各有至少 15 个细胞。仅限样本批次 2 时，共有克隆为 **0** | 单一母库，主 RNA 面板为处理前和后期恢复群体。额外 30 小时 RNA 属于另一高剂量。已有 gDNA 可检查存活群体，RNA 覆盖不足以做匹配批次的开环中点验收。[样本与条码覆盖](clonmapper_support.json) |
| GSE279162 | 独立于 LARRY 的六处理谱系研究，初始 RNA 与处理后六臂检出。1,401 个整克隆评估已完成，892 个克隆在不同处理后有不同的检出标签 | 同一 WM989 条码母库，六处理的主数据没有匹配的过程间隔或多个暴露点用于训练真实中态。[六臂复验](WM989_DETECTION_RESULTS.md) |

[LARRY 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7608074/) · [人源 cHSPCTrack 数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE334867) · [ClonMapper 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11956957/) · [六处理研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC13261651/)
