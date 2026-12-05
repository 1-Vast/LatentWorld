# 预注册配置与证据状态

mechanism_protocol.json 是本项目下一轮的示例科学门槛，包含背景留出、强基线、重训删除和结构置换。它不是预先证明足够功效的统计方案；数据规模、独立单位、实际可检测效应需按准入结果确定。

current_evidence.json 只绑定本轮候选代码和已经收到的证据。缺少新候选的真实数据训练/划分/预处理与测试结果，门槛会返回 insufficient。这是正确状态，不能复制旧 R2 的候选摘要或编造缺失哈希来使其通过。

core 工程门槛位于核心包 validation 目录，单独判定数值实现。工程通过不会自动改写新机制的科学状态。

运行科学门槛：

~~~bash
python LatentCellWorld_research_R3/run.py gate \
  LatentCellWorld_research_R3/research/configs/mechanism_protocol.json \
  LatentCellWorld_research_R3/research/configs/current_evidence.json
~~~

退出码 2 在当前包中是预期结果，因为缺少科学晋升所需的真实数据证据。实际研究结束后，在新文件中提供与固定 protocol 绑定的逐独立单位配对结果、原始 artifact 摘要和真实检查记录。

确定性凸拟合无需伪造三个“训练种子”重复；该例的训练种子下限为 1。若比较不同预训练 encoder 检查点，或随机神经模型，则按协议报告全部种子；随机控制的种子不是额外生物重复。
