# 使用 RNA 群体状态与共享转移

以下命令在仓库根目录运行。前四条使用随报告发布的真实数据，七个独立 Jerber 测试供体的起点和已知日程已单独制成查询文件。可用 `python`、NumPy、PyTorch 的 CPU 环境重跑。

```bash
python main.py pretrain --preset small --data research/2026-12-02-core-integration/production/inputs/static.npz --config research/2026-12-02-core-integration/production/config.json --out runs/representation.pt --seed 23 --steps 100 --batch 8 --cap 16 --lr .001 --eval-every 20
python main.py fit-transition --parent runs/representation.pt --data research/2026-12-02-core-integration/production/inputs/edges.npz --out runs/base.pt --seed 23 --steps 120 --batch 8 --cap 16 --lr .001 --eval-every 20 --horizon 2
python main.py rollout --checkpoint runs/base.pt --query research/2026-12-02-core-integration/production/inputs/query.npz --out runs/future.npz --seed 23
python main.py evaluate-rollout --checkpoint runs/base.pt --data research/2026-12-02-core-integration/production/inputs/edges.npz --out runs/holdout.json --cap 16 --seed 23
```

### 输入哪些观测

| 问题 | 输入和输出 |
|---|---|
| 部署时有什么 | 输入是起点的归一化 RNA、测量掩码及已知的实验协议。按训练使用相同基因和表达单位。每条开环路径只初始化一次，后续步骤读取上一段预测隐状态。输出包含逐步的群体表达均值、隐状态均值和对应路径索引。 |
| 知道哪些时间 | `elapsed_hours` 为该段协议实际经过的小时。`--progress-head … --progress-level cell` 或 `population` 可随 `predict`、`rollout` 评估起点的相对进度。选择与当前过程、表达单位和观测层级相符的头。 |
| 如何训练真实先后关系 | 每条轨迹给出 `trajectory_id`、从零连续的 `step_index` 和起终群体 ID。上段终点连接下段起点，划分单位覆盖整条轨迹。记录真实供体与采样身份，跨研究映射提供 `donor_identity_source`。 |
| 如何声明动作 | `event` 的整数 0、1、2、3 依次表示自然、施加、继续、撤除。在两段间更换化合物时，各段使用实际施加的药物描述和剂量。撤除后的暴露记忆只来自预测状态，效果需用实测撤药终点验证。 |
| ATAC 来自另一批细胞 | 在静态训练归档中提供按同一可靠分层形成的 `group_aux_x/mask/names`、`source_stratum`、`group_aux_stratum`、`group_aux_source_id`。每行表示一个独立采样群体的特征均值。只有同细胞测量才填 `paired_x/mask/names`。在预训练配置中指定实际维度并设正的 `paired_prediction_weight` 才训练辅助读出。 |
| 如何评价 | `evaluate-rollout` 在用于拟合的原数据档内按留出组汇总。查看每个跨度的保持起点、实测中态重启、同条件交换中态和直达岭；共同起点、背景和时距齐备时另给真实路径差。无可匹配组时结果为空。 |

### 从自然历史进入药物阶段

`fit --parent runs/base.pt --transfer inherit` 使用自然历史的基础参数训练单药模型。`reset` 在相同表征上恢复基础参数至拟合自然历史之前；`freeze` 保留已训练的自然漂移并允许学习动作响应。三种设置共用相同的剂量、对照、划分和更新预算，结果可在药物报告中比较。把产出的单药检查点传给 `fit-transition --parent … --horizon 2` 可在另一个有真实多段顺序及终点的档案上校准。同期载体作为起点代理时填 `source_kind=contemporaneous_control`。药物与标准化输入的例子见[药物归档](drug/PROTOCOL.md)。

### 只有少量群体均值时

`fit-compact` 读取训练用 `histories[群体,阶段,基因]`、`feature_names`、`elapsed_hours`。`predict-compact` 读取同单位、同基因顺序的 `initial[群体,基因]` 与计划间隔。训练阶段均值仅在日程已知且匹配时使用，可用 `--no-stage-means` 移除。完整可执行的例子会从两个真实研究中构造输入，经公开 CLI 重新训练，并逐值对照留出预测。

```bash
python -B research/2026-12-02-core-integration/verify.py
```
