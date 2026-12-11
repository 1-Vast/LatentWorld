# 共享隐空间专项审查

分支的三项相关历史决定约束了本轮设计。已有实验比较了亚群占比与亚群内表达联合推进，Cuomo 的跳过首段特异更新对照优于该方案。让第二步在训练时读入自身预测中态可改善部分两步开环，第二动作的群体特异收益仍不稳定。同一 RNA 的两块表示接入联合 ODE 的历史实验中，五个预测步均更支持关闭跨块连接。因而本轮先辨认一个压缩坐标是否保留独立未来读出，暂缓叠加另一块状态反馈。[亚群方案和强对照](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-04-world-core/REPORT.md) · [训练与中态续推](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-04-five-phase/REPORT.md) · [跨块动力学消融](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-02-joint-dynamics/REPORT.md)

Cuomo 的四区间微状态已使用训练培养的 D3 与 D1 平均表达差选轴，再以训练细胞分位数定边界。因此在这四个区间上比较“静态”和“未来”分区，只能归因于第二层粗粒化的学习信号。若要检验纯静态预训练或从 RNA 端到端学习坐标，需要独立重建第一层编码器，并对预训练研究、供体与样本重叠单独核查。[微状态训练实现](../../multistep-intervention/2026-12-11-action-conditioned-distribution-flow/natural_kernel.py)

另以内容哈希跨目录核对研究报告、协议和 README。冻结分支有 466 份此类文件，其中 390 份能在本地研究归档找到内容一致的副本，比较容许 LF/CRLF 差异。其余 76 份只表示没有完全相同的副本，可能经过合并或改写。[逐文件对应](report_crosswalk.json)

本地工作区没有 Git 元数据。以 Git 智能协议获取 research 分支的提交和完整文件树，对 src、tests、research 的同路径文件同时校验原字节及 LF 标准化后的 Git blob。冻结提交为 6566b0d1354987acabc501d3c0217d07e7effcf7，当时 main 为 3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f。src 有 17 个共同文件，其中 11 个内容不同，另有 7 个仅本地、12 个仅分支。研究归档有目录重排，路径差集不能计作新实验。未将分支覆盖到本地。[详细路径](branch_audit.json) · [冻结分支](https://github.com/1-Vast/LatentWorld/tree/6566b0d1354987acabc501d3c0217d07e7effcf7)

分支编码器支持固定程序锚点，转移文件包含以固定群体坐标拟合等步长仿射映射的接口。分支最新报告已覆盖 Cuomo 本人中点更新、SUM-seq 新路线响应方向和 WM989 个人记忆的阴性结论。同一批数据重跑不计新的独立生物验证。在功能决策研究中，使用实测混合培养参考预测另一组成的药序，按亚群增长和同信息直接计数均为 23/24，缺少可以归给世界模型的增益。[编码器](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/src/world/encoder.py) · [分支阶段报告](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-11-action-conditioned-distribution-flow/REPORT.md) · [功能决策历史](https://github.com/1-Vast/LatentWorld/blob/6566b0d1354987acabc501d3c0217d07e7effcf7/research/2026-12-04-second-core/REPORT.md)

本地新增的同容量速度匹配对端点拟合、以及 WM989 第二动作遗憾，已分别区分训练目标与群体背景效应。单一培养中前史影响 RNA 读出，但本人标记尚不能改善换药选择。已实测的自然分化中本人观测增量有收益，同预算直达仍占优。[本地研究和原始分数](../../multistep-intervention/2026-12-11-action-conditioned-distribution-flow/REPORT.md)

本轮未解决的问题是，压掉的细分状态差是否会改变后续分布。VAMPnets 以时间配对数据学习慢动力学表示并用长时间转移检验；Cuomo 的不同时点只配对到培养群体，故这里检验群体分布的闭合，不能把单细胞当成前后配对轨迹。在固定共享转移的参照实验中，把四种微状态归为两类，检验同一粗状态内部是否仍有不同的未来读出。独立供体预测和模型代数分别计分。[VAMPnets 原文](https://www.nature.com/articles/s41467-017-02388-1) · [预测状态原文](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)
