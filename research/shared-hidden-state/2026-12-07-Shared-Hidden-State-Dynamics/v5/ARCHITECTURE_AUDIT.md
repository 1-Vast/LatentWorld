# 模型与监督审计

冻结上游提交 `3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f`。

| 入口 | 实际计算图 | 与本轮可比较的部分 |
|---|---|---|
| `src/world/model.py::initial_state` | `GeneEncoder → latent calibration → z, valid, context, source_time_hours` | 观测状态的支持点、有效位与上下文组成递推接口 |
| `src/world/model.py::step` | `state → ProgramAnchoredTransition → node_mean`，合法动作、时长、阶段与协议显式输入 | 真正递推，经 `rollout` 下次调用 |
| `src/world/model.py::_condition` | 同一 source 分流到递推 anchor 与原始编码 population slots，再拼动作 token | 原始 slots 和动作 token 都是 Flow 的额外条件 |
| `src/tasks/rna_prediction.py` | Flow 对条件残差生成，中心化后加到 anchor，再解码 | `tau` 是生成积分时间。状态锚点、额外 slots 与方差预测可分开干预 |
| `natural_gpu.py` | 独立表达袋编码平均 → 条件残差转移 → 同参数再转移 → 独立读出 | 输入为固定日程与群体状态，实际自然终点标签和异袋差分 |
| `e04_model.py` | 遮蔽编码 → 静态目标重建或预测 | 按供体隔离学习表达，D2 测试单独冻结迁移 |
| `e05_response.py` | 同期车辆孔表达编码 → 真实或共同响应监督 | 两个物理车辆孔分别作输入和标签参考，按重复块留出 |

Flow 原生臂与未来状态条件臂共享原生模型的固定 encoder、transition、decoder 和 Flow 架构。匹配训练更新。交换源 slots 时固定 anchor、动作 token 和随机噪声。交换 anchor 时固定原 Flow memory，保留渐进采样。该消融以自然历史边为对象。
