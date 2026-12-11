# 有缺测群体分支的原生世界模型训练入口

`train_panel.py` 使用 v4.1 的逐细胞编码、参照动作、共享转移和 RNA 解码。用同一个入口选择现有转移、低秩修正或等容量 MLP，也可独立启停分支及群体交互监督。两个发育/培养分支从首段开始就不同的记录和共同首段后更换第二动作的记录具有不同含义，可分别评价整条路径差或同中态的下一动作差。[可复用算子与损失](branch_world.py) · [训练、评价、无标签预测](train_panel.py)

## 运行

环境使用项目已有的 Python、PyTorch、NumPy，`PYTHONPATH` 指向包含 `src/` 的 v4.1 项目根目录。以下示例在本目录执行。示例数据转换需要已归档、从作者实测细胞重新聚合的 LARRY `cells.npz`。[旧版数据准备](../../2026-12-04-branch-learning/native/prepare_cells.py)

```bash
export PYTHONPATH=/root/autodl-tmp/lcw_world_release_20261204_verify/code
export OMP_NUM_THREADS=1
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
"$P" prepare_larry.py /root/autodl-tmp/lcw_nativebranch_20261204.ep0kPF/cells.npz fold0.npz --fold 0
"$P" train_panel.py fit fold0.npz study.pt --device cuda --config config.json --operator lowrank --rank 3 --branch 0.5 --interaction 0.5 --comparison paths --steps 24
"$P" train_panel.py evaluate fold0.npz study.pt --device cuda --predictions evaluated.npz
"$P" train_panel.py predict fold0.npz study.pt --device cuda --predictions rollout.npz
```

默认 `--operator native --branch 0 --interaction 0`。保持随机种子和输入一致，再分别打开分支监督或改为 `--operator lowrank`，即可比较原生、BPS、SSO 和组合四种配置。`--operator mlp` 提供等容量对照。凡进入训练的群体，不允许用 `evaluate` 计为留出。单纯推理使用 `predict`，输入可以完全删除 `target`。输出记录群体 ID、协议 ID、基因顺序及观测空间每段预测。`fit` 和 `evaluate` 的 JSON 返回每项实测数和 RMSE；没有相应监督或比较对象时指标为 null。模型权重、训练群体 ID、基因与动作特征名称、配置、损失和训练侧尺度均写入研究检查点。加载时严格校验配置及特征顺序。只在研究 CLI 读取此检查点。

## 面板格式

输入为禁用 pickle 的 NPZ。用已有实验协议及元数据完成配对；输错的生物分层无法仅靠数值矩阵自动识别。群体与处理臂内可独立取样细胞。目标是该群体的实测 RNA 均值，样本 ID 和基因顺序应在预处理时固定。

| 字段 | 形状与含义 |
|---|---|
| `source` | `[P, cells, G]`，起点细胞 × 基因 RNA，同一可比的表达单位。NaN 是未测基因，整行 NaN 为填充，每个群体至少有一个有效细胞。|
| `target` | `[P,H,A,G]`，各群体、时距与臂的 RNA 均值。缺基因、缺臂、缺中态均置 NaN。相同干预前缀共享的测量可只写一次；若多次填写，同一坐标实测值必须一致，应在制表时先汇总技术重复。|
| `population_id, split, protocol` | 长为 P，前两项是无 pickle 字符串或可转成字符串的 ID，第三项是协议表从零开始的整数下标。同一生物群体跨协议归同一划分，每个群体与协议组合只有一行。默认训练标签 train，评价与无标签推演使用 test，可显式指定 `--split`。|
| `actions, references` | `[S,H,A,D]`，每个协议的各臂、各段有效动作及对应参照动作的 D 维向量。由部署可见信息预先编码。剂量如需参与，应列为命名的动作特征。|
| `hours, events` | `[S,H,A]`。每段实际小时或 NaN 表示未知，事件为原生整数 0 自然、1 施加、2 继续、3 撤除。缺时长直接传 None。各臂时距或参照处理不一致时分开评分。|
| `gene_names, action_features` | 长为 G 和 D 的唯一、有序特征名称。|

第一步从训练起点的可见表达逐基因估计尺度。未见基因使用 0 为中心、1 为尺度，原生掩码会隐藏未测起点基因；它们的预测能力需另行验证。每次只从当前隐状态取得下一状态。每个独特的共同首段只运算一次，再把同一预测中态传给所有后续分支。每个时距在观测单位打分。默认 `siblings` 只比较实际时长与参照处理序列相同且此前各段动作、事件都相同的分支；`paths` 可比较从早期就已不同的整条计划。不同协议索引的群体始终分别构造交互项。相同首段内若没有真正分叉，各群体只提供一个端点监督。计算时按实际可测的标量分别平均；完整均衡的两臂面板退化为上一轮的三项平方损失。缺测随处理或表达强度而变可能使这些均值有偏，需报告覆盖数。

低秩修正直接叠加到原生转移的细胞内动作分量。当前程序状态决定各共享方向的强度，两次计算相同背景下的实际动作和参照动作后作差，参照时严格抵消。低秩算子支持任意正整数秩。若同时要求普通 MLP 的参数量与低秩模型精确相等，MLP 的隐层宽度应为 4r/3，因此 MLP 对照只接受 3 的正整数倍。默认秩 3 对应宽度 4。API 的 `attach_operator(world,"lowrank",3)` 可以接在已加载的原生模型上，保留原有的坐标、权重、设备和冻结标记。接入已训练模型时，调用者须沿用原检查点的数据尺度和动作语义。本 CLI 的面板实验从同一随机种子新建原生模型，未声称实现不同检查点间的生物特征自动映射。

此入口针对可在单设备内存中容纳的群体 RNA 面板；全批训练使参与差中差的不同群体在同一更新中可见。预测读出为 RNA。上一轮的功能药效使用单独的真实功能终点读出，不能把两个 RNA 分支的距离解释为选药效用。[功能读出对照](../../2026-12-04-branch-learning/native-functional/REPORT.md)
