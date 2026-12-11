# 模型接口审计

冻结自然诊断以每群 16 维 PCA 均值为状态。主干 `initial_state` 保存逐细胞 `z`、有效掩码和输入侧上下文。`step` 用 `node_mean` 推进状态，并在有实际给定时长时推进时钟。`rollout` 对各段复用该步进接口。Ridge 结果不能直接作为逐细胞主干表现。

终点生成器 `generate_endpoint` 使用条件记忆采样残差并叠加转移均值，因此终点拟合分数会同时反映转移、条件路径和解码。原生校准先冻结权重，再依配置开放 drift、protocol、transition 或 action 编码参数。若进入 FRALT，需冻结读出参数并保留其输入梯度，同时记录观测映射、读出散列、参数梯度和错换对照。 [主干](../../../src/world/model.py#L66) · [状态转移](../../../src/world/transition.py#L363) · [编码器](../../../src/world/encoder.py#L48) · [损失](../../../src/world/objectives.py#L102) · [校准](../../../src/world/trajectory.py#L125) · [终点生成](../../../src/tasks/rna_prediction.py#L113)
