# 将已训练的八维状态和观测更新迁移到外部分化研究

主方法使用 source 包中完整冻结的 predict4 场、Cuomo 的时间尺度与阶段参考、Tabula 表示、基因半集、两套八基因面板和更新增益。HUES8 与 GSE98411 均按记录的日程映射到 Cuomo 起始后的 0、24、48、72 小时。来源标识始终保留真实研究，计算时明确使用 Cuomo 条件。不同组织、分化阶段和测序方式造成的时钟偏移包含在外推误差中。整个外部脚本只有前向计算，外部起点、切点及终点均不用于重新估计任何参数。

| 外部来源 | 实验单位与任务 | 数据和暴露 |
|---|---|---|
| HUES8，GSE114412 Stage 5 | 一条人胚胎干细胞系的两个胰腺分化批次，每个预处理节点 64 个单细胞。每批两个切点后 24 小时窗，加上从第一个切点继续到第 3 天的一个 48 小时窗。按批次等权。 | 作者 inDrops 矩阵在原项目已复核，全库每细胞 CP10k 后取 log1p。正式 2,048 个基因中 1,978 个唯一符号匹配，predict4 所需的 1,565 个共同输入均实测，两个八基因面板均完整。先前项目曾使用 HUES8 评分。[原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC6903417/) · [独立原始计数复核](../../time-and-dynamics/2026-12-10-stage1b-improve/external/hues8_verify.json) |
| Blake，GSE98411，人源群体 RNA | 作者群体计数按供体、分化批次、实际采样时间配对。所有比较先汇总批次内窗口，再在供体内等权汇总批次，最后等权汇总供体。 | 由独立准备程序在服务器构建与父模型相同顺序的 2,048 轴及实测掩码。每个 bulk 样本作为一个表达向量编码；部署的单细胞群体模型因此同时跨来源和测量方式。报告实测面板数、起点缺失轴、供体和批次数。按本项目既有记录，该来源此前限目录核查。[原始 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98411) · [节点准备](blake.py) |

### 评估

在同一培养内生成 0→24→48、24→48→72 和 0→24→48→72 小时的完整窗口。后两次未来读出以同一更新后的中态为起点，继续真实间隔，再用当前端点的 Cuomo 训练参考恢复绝对 RNA 尺度。按原训练协议，joint、short_only、两种定向基因半集和两个观测面板全部列出，评分仅限对侧半集中源和目标均实测的基因。基因和时窗的可计分数随结果保存。

基线包括保持本人起点实测 RNA、Cuomo 训练共同阶段均值、冻结开环、当前状态误差定向的更新、相同八个读数但直接校正最终状态、等监督半集且使用起点全 RNA/原生状态/创新的 native 模型。另列使用完整训练终点标签的原 direct0 与 direct8；它们只在原本有训练定义的切点后 24 小时评估。每个来源给出各供体或培养池、各后续时长的指标。

外部接口如在非面板起点轴缺测，predict4 以相应 Cuomo 训练阶段的平均表达代入，直接头用其原训练参考代入。每个实测状态均带独立掩码。若切点面板不全，缺项的观测创新置零，直接头用相应训练参考代入，这类降信息预算窗口单列；完整八标记结果始终单独评分，零标记窗口不计入观测更新对比。

Blake 作者计数表不含原始 MT 面板，非 MT 面板缺 RPS4Y1。先只查平台基因轴，固定保留另外七个标记。在两套旧面板共 16 个基因外，按原训练培养内去阶段均值后的加权方差排名选择最高且在 Blake 实测的非 MT 基因，同分按正式轴索引。补充面板候选筛选和源侧拟合完成后才开放外部表达数值。原基因半集分配保持不变，仅把新标记也从训练方向的目标和两面板正式评分中剔除。原七标记使用历史八标记训练增益，只消费可测七项。新八标记在相同源研究训练，继续复用同一八维场、表示和 RNA 读出。另在完全相同的新权重上丢弃第八项切点创新，分离实际新观测与更换源训练面板的作用。三者采用相同终点基因，检查盲推和评分掩码逐值一致。时间条件直接头和原生全起点直接头与新未来增益使用相同半集监督；全源标签的 direct8 另列。

Cuomo 已见来源的正式留出原始细胞袋另作两种校准复核。首先以原始掩码重跑全流程，比较全部适用 query 上的开环、两种更新、end 和 native 与既有输出。其次分别对同一批 Cuomo 留出细胞施加每个外部平台的共同实测掩码，重新通过冻结的 Tabula 编码器，再按外部推理流程评分。该敏感性只检验轴缺失，不能模拟不同实验的细胞组成、平台测量误差或 bulk 聚合。推理入口另替换终点行索引，检查预报独立于终点观测。

### 远程入口

同目录使用新实验输出，旧 RNA 实验源码与原生核心应在 PYTHONPATH 中。以下命令中 FUTURE 指运行 future_update.py 后含 queries.npz 及 8 个冻结增益目录的路径，NODES 为可选的 GSE98411 节点文件。

```bash
R=/root/autodl-tmp/lcw_rna_pretrain_dynamics_20261210
C=/root/autodl-tmp/lcw_stage1b_twenty_20261210
D=/root/autodl-tmp/lcw_corpora_20261204
PYTHONPATH="$R:$C/native:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 python -B external.py \
  --hues8 "$C/external/hues8_edges.npz" --formal "$D/large/temporal/edges.npz" \
  --parent /root/autodl-tmp/lcw_state_law.6orkOt2q/tabula-parent.pt \
  --capacity "$R/capacity" --panel-control "$R/panel_control" \
  --future "$FUTURE" --nodes "$NODES" --out "$OUT" --device cuda
```

可单独运行 HUES8，省略 --nodes。新增来源的 NPZ 应含 feature_names、逐节点 rna、布尔 observed、冻结 native 24 维、唯一 node_id、可跨时连接的 group_id、donor_id、hours、study 和 parent_sha256。每份权重、完整外部预测和供体记录均留在授权服务器。主要支持范围以实际运行回执为准。

Blake 覆盖匹配的补充方案使用相同代码环境。source_fit 保存源训练面板、直达权重、各观测增益及源研究的判别半集。

```bash
PYTHONPATH="$R:$C/native:$PYTHONPATH" OPENBLAS_NUM_THREADS=1 python -B supplement.py \
  --nodes "$NODES" --edges "$R/pretrained/edges.npz" --capacity "$R/capacity" \
  --panel-control "$R/panel_control" --catalog "$D/catalog/genes.tsv" \
  --future "$FUTURE" --out "$SUPPLEMENT"
```
