# STATE_CONTRACT_AUDIT · 递推状态与监督对象的一致性

**E00 产物**（LW-STATE-008）。写于 2026-12-08。
**范围**：只审本工作区实际在跑的代码；公开主干 `1-Vast/LatentWorld@3829c6b` 由独立审计线核对，结论另附。

## 0. 先登记三个不同的实现（不能混称）

| 编号 | 位置 | 提交 | 是否产生本轮证据 |
|---|---|---|---|
| **I1 研究仓库（世界模型本体）** | `D:/cell/projects/LatentCellWorld/`，分支 `world` | HEAD `f5f573348f78672f7a04bd29743dd29c8d1d2691`，remote `1-Vast/cell.git`，工作树有未提交改动 | 否（本轮的 82 窗数字不来自它） |
| **I2 自然时序实验管线** | `research/…/v5/src/natural_gpu.py` → 远端 `natural/` | 随 v5 冻结 | **是**。82 窗 / 76 留出窗 / 全部 E17、R2、R4a 的数字都出自这里 |
| **I3 公开主干** | `github.com/1-Vast/LatentWorld` | `3829c6b9aa84e01c748a8c28e8e9cb932e6ac16f` | 否 |

**I1 与 I3 同名功能但不同仓库；I2 是另一条代码路径。** 本轮凡说"契约"，必须指明是哪一个。备忘录 §3.1 与 LW-STATE-008 §3.1 描述的是 **I1/I3 的契约**；我们此前的负结果出自 **I2**，而 I2 没有这个问题（见 §2）。这是本轮最先要钉死的事实。

## 1. I1 的状态契约（证据到行号）

### 1.1 state 里有什么

`_encode_source` 写入 `z`（支持点集合）、`valid`（有效掩码）、`coords`/`coord_valid`（空间几何，可选）、`context`、`source_time_hours`（`world/model.py:55-74`）。

### 1.2 递推写回的是哪个字段

```python
# world/model.py:93
result = {**state, "z": out["node_mean"]}
```
`step()` 只替换 `z`；`valid`、`coords`、`coord_valid`、`context` **原样继承**（`world/model.py:94-99`）。`source_time_hours` 按时长累加，或在时长未知时删除。

### 1.3 训练监督的是哪个对象

```python
# world/objectives.py:111-116
anchor, mem = model.condition_on(source, action, null_action, source_kind, spatial_mode)
y = model.normalize(model.encode(target))
target_mean = masked_mean(y, v)
mean_loss = F.mse_loss(anchor, target_mean)
```
而 `condition_on` 返回的是 `info['mean']`（`world/model.py:159-161`），即 `masked_mean(node_mean, valid)`（`world/transition.py:440`）。

**所以：递推的张量是 `node_mean`（逐支持点），直接监督它的只有它的**均值**。**

## 2. 六个契约问题（I1 与 I2）

| # | 问题 | I1（世界模型本体） | I2（产生 82 窗数字的管线） |
|---|---|---|---|
| Q1 | 递推状态与监督状态是同一个张量？ | **否**。递推 `z←node_mean`；监督 `masked_mean(node_mean)`。均值相等不蕴含逐点相等 | **是**。`natural_gpu.py:38-49` 中 `middle = model(a,k1)` 同时被 `(middle-b)²` 监督，`last` 由 `middle` 推出 |
| Q2 | 生成的支持点会写回下一个 state？ | **否**。`generate_endpoint` 的 `z = info['mean'] + flow residual`（`tasks/rna_prediction.py:123`）只用于解码与表达/方差评估，不回写 | 无生成器（点状态） |
| Q3 | 除均值外有没有对递推张量的分布监督？ | **有，但对象不对**：`flow_loss` 学的是**目标群体**的中心化残差在 `mem` 条件下的速度场（`objectives.py:117-124`），`variance` 项（权重 **0.05**）作用在**解码后的 RNA 空间**（`objectives.py:126-131`）。二者都不要求 `node_mean` 自身的形状正确 | 无。状态是 `encode(bag).mean(0)` 一个点（`:238`），形状信息在编码后即被均值掉 |
| Q4 | `step` 之后派生字段是否重算？ | **否**。`valid`/`coords`/`coord_valid`/`context` 全部继承（`model.py:94-99`）。多步后支持点变少/变多时不会更新 | 不适用（单点） |
| Q5 | 训练与推理的 context 构造一致？ | `_transition_field` 每次传 `state.get("context")`，而 `context` 从未在 `step` 中更新（`model.py:78-83, 93-99`）→ 多步时第二段仍用起点的 context | 日程 one-hot 由真实协议给出，训练/推理一致 |
| Q6 | 是否有第二条 loss 路径对同一状态施压？ | **有**：`spatial_endpoint_loss` 是分布/矩校准（energy distance + 空间协方差，`objectives.py:134-172`），但它作用于 `node_mean` 的**空间分支**，且要求源/目标都有观测图 | 无 |

**结论（I1）**：备忘录的架构诊断在 I1 上**成立**——递推张量与监督张量不是同一个对象，分布监督落在生成路径上而非递推路径上。**在 I2 上不成立**——那里两者是同一个点张量。此前所有负结果都出自 I2。

**结论（I2）**：I2 的问题不是"两条路线不一致"，而是**状态在构造时就丢掉了群体内分布**（`encode(bag).mean(0)`）。R4a 已量出：补上离散度后，同一读出对未来均值的误差从 −2.3%（vs 共同参照）变成 **+1.4%**，且打乱离散度会掉到 −31.5%。

## 3. 这对 E01（冻结形状干预）的直接含义

E01 的 C0–C9 只能在 **I1** 上做才有意义（I2 没有 Flow、没有支持点）。远端已核验可用的冻结权重：

- **原生递推头**：`lw_protocol_20261207/evidence/native-baseline/transition.pt`（`load_stepper` 装载，`world.step` 即生产递推）——2026-12-08 更正：此前误记为缺失。
- `lw_state_007/20261208/natural/pca/{7,17,29}-{0.25,0.5,1.0}-{teacher,stopped,bptt,mixed,direct,independent,rank4}.pt` —— I2 的转移权重（可作 C0/C5 的对照而非主体）；
- `lw_state_007/20261208/flow/main/flows.pt`、`flow/main/flow.json`、`flow/distribution_verified/flow.json` —— **原生 Flow 与仅未来状态条件 Flow 的冻结权重存在**，C1/C2 可直接复用，不必重训。

## 4. 仍需确认（不能从源码判定）

1. I1 实际加载的 checkpoint 走过哪条 training 路径（是否真的调用 `endpoint_loss`，还是只跑了 `reconstruction`/`spatial_endpoint_loss`）。**必须读 checkpoint 的 config 与训练日志才能定。**
2. `node_mean` 的逐点语义：它的 N 个支持点是否对应真实细胞（代码注释说"acquire no measured cross-time cell identities"，即不对应）。这决定 C1–C5 的支持点预算如何取。
3. I3（公开主干）与 I1 的差异范围——由独立审计线给出。

## 5. 本轮不做

- 不改 I1/I2 代码；不在 v6 之外写任何文件。
- 不把 I1 的契约缺陷直接当成 I2 负结果的原因（那是两条路径）。

## 6. I3（公开主干 3829c6b）独立审计要点

独立审计线只读 GitHub raw 取证（本地副本**不含** `3829c6b`，最近的 `9cca80e` 已把 `src/tasks/*` 并进 `src/world/*`，不能代证）。与本文件 §2 一致之外，新增五条：

1. **对递推张量的分布监督全仓只有一处，且默认关闭**：`spatial_endpoint_loss`（`objectives.py:134-164`，energy distance + 图加权协方差）由 `spatial_endpoint_weight` 打开，**默认 0.0**（`training.py:36`）。默认配置下 `node_mean` 完全无分布监督。
2. **存在第二条 trainer 直接监督递推张量**：`trajectory.py:258-281` 用 `(state_mean(state) − target_z)² + 逐点解码均值对观测 RNA 均值`。即"递推张量被监督"在 `fit_transition` 路径上成立，但**仍然只有均值与逐点解码均值**，没有分布项。
3. **生成的支持点永不写回 state**：`generate_endpoint` 只返回字典（`rna_prediction.py:113-127`），全仓 `node_mean` 的消费点仅 `model.py:93`、`objectives.py:146`、`rna_prediction.py:140/212`、`transition.py:434-440`。
4. **训练/推理三处不一致**：① `spatial_mode` 训练取 config、推理恒默认 `'real'`；② `freeze_representation` 只冻结 encoder/decoder，`population` 仍 `train()`，于是 `modality_dropout` 只在训练生效；③ 直接调 `forward` 不传 `null_action` 时 reference 退化为零向量而非训练用的 vehicle token。
5. **契约被测试固化**：`tests/test_state_rollout.py:41-70` 断言 `second["context"] is start["context"]`、无效点恒 0、`state_mean(step(...)) == condition_on(...)`。改契约会先撞测试。

**与 E01 的连接**：第 1 条 + `step` 的保均值实测（`evidence/e01_mean_preservation.json`，输出均值对输入分布只敏感 4.5e−4）共同说明——**当前契约里没有任何一条通路让群体形状影响下一步读到的均值**。这不是训练不足，是结构。
