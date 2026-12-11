# 研究材料与复算入口

各实验在同一台授权服务器上完成。研究目录含代码、协议和聚合评分。完整权重、原始矩阵与逐项预测按下表保存在服务器；使用相同研究数据的补充分析共享对应目录。

| 研究 | 服务器目录 | 复算说明 |
|---|---|---|
| 来源核实、代数例、独立审查 | /root/autodl-tmp/lcw_direction20_prior.6i5hvvGf | [四个独立复核命令](evidence/REVIEW.md) |
| 四人造血及 HL60 新生标记 | /root/autodl-tmp/lcw_partial_direction.WlGgMXhA | [研究说明](direction/REPORT.md)、[HL60 数据与冻结规则](direction/HL60-PROTOCOL.md)、[服务器独立重训比对](direction/hl60-replay.json) |
| 培养特异记忆与稳定写入 | /root/autodl-tmp/lcw_memory_risk20.1HjP4iHH | [依次运行的脚本、数据及对照](memory/REPORT.md) |
| 固定药对的功能区间 | /root/autodl-tmp/lcw_memory_risk20.1HjP4iHH/action | [真实效用与数值优化的独立复算](action/REPORT.md) |
| 原生两段神经推进和联合四格 | /root/autodl-tmp/lcw_direction20_native.otG3vdM0 | [实验与硬件数值核对](native/REPORT.md) |

下列命令在服务器研究包的 native 子目录运行，将新输出保存在单独的临时目录。需要原实验归档中的冻结神经检查点、起点采样记录和全部观测标签。第一次方向实验的代码在服务器原生目录的 original 子目录，对应 [最初指纹](native/freeze.sha256)。随后加入联合实验的回调，对应 [追加实验指纹](native/joint-lock.sha256)。普通运行不传回调。

~~~bash
P=/root/autodl-tmp
PY="$P/latentcellworld_validation_20261130/mirror/venv/bin/python"
export PYTHONPATH="$P/lcw_noema_gate_20261204.mdiaP30r/public"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=$(mktemp -d "$P/lcw_direction20_replay.XXXXXXXX")
"$PY" run.py "$OUT/results"
"$PY" score.py "$OUT/results" "$P/lcw_ema_ablation_20261204.QzePYI/data" "$OUT/scores.json"
"$PY" gradient_check.py "$OUT/results"
"$PY" joint.py "$OUT/combined"
~~~

按本轮预先记录的口径比较两队列的 scores.json 和 joint-scores.json，保留逐培养分数。从另一个目录调用 [check_native.py](evidence/check_native.py) 可直接审查训练与测试来源、重新读取真实终点并计算主评分与联合评分。不同研究的输入采样和状态维数以各自协议为准。
