# 研究候选晋升门槛

`promotion.py` 是纯 Python 的证据契约检查器。通过意味着**所提交的证据满足预先声明的协议**，不意味着脚本已独立审查原数据、原训练或真实因果机制。它不自动覆盖 `src`，也不把一个预测分数的改善升级成机制已被证明。

## 独立声明

|claim|含义|额外必要对照|
|---|---|---|
|`engineering`|代码的约束、数值性质和测试通过|`unit_tests`、`numerical_invariants`|
|`prediction`|给定协议下预测超过强基线|`strong_baseline`|
|`mechanism_function`|机制在预测中有可归因的独立作用|强基线、`necessity_refit`、`structure_intervention`|
|`mechanism_reuse`|已学机制可跨条件复用|上述对照，再加 `frozen_transfer`、`initialization_transfer`|
|`unseen_action`|未见 action 终点预测|强基线、互斥 action 身份、真实干预终点、多于一个非参考 active action|

每个 claim 有自己绑定哈希的 protocol，不允许用工程 claim 覆盖科学 claim，也不支持自动认证“真实因果机制已识别”。

机制对照的语义必须写在 artifact 中。例如：

- `necessity_refit`：完整机制对比删除机制后重新训练的对照，容量和预算差异单独核查。
- `structure_intervention`：固定其余参数，对机制做合适的结构打乱/替换；不是把 action 全删掉。
- `frozen_transfer`：先前训练条件得到的冻结机制与匹配随机冻结机制的比较；仅在宣称静态迁移时要求来源为静态训练。对应 action 接口与观测读出一致。
- `initialization_transfer`：先前机制先验的收益对比匹配随机/不共享先验，训练预算一致。对非凸模型可比较初始化后微调；对本轮凸模型比较 tethered 真先验与 tethered 匹配随机先验，不能把随机初始化当成不同方法。

检查器无法根据模型名判断对照是否真实成立，必须保留 `intervention_semantics` 与 `compute_capacity_match` 的可追踪审计证据。

## protocol 格式

完整可执行示例在 `test_promotion.py::fixtures`，其中数据明确是合成契约测试，并非用户真实实验。生产 protocol 示例：

```json
{
  "schema": "lcwm.promotion.v1",
  "claim": "prediction",
  "evaluation_axes": ["ood_background"],
  "minimum_counts": {
    "n_independent_units": 4,
    "n_datasets": 1,
    "n_contexts": 2,
    "minimum_training_seeds_per_unit_condition_axis": 3
  },
  "comparisons": [{
    "id": "against_rna_krr",
    "role": "strong_baseline",
    "candidate_arm": "candidate",
    "reference_arm": "rna_krr",
    "metric": "population_mean_rmse",
    "direction": "min",
    "min_relative_gain": 0.05,
    "min_winning_fraction": 0.75
  }],
  "max_negative_fraction": 0.0,
  "require_calibration": false
}
```

这里的 4、2、3、5%、75% 均是**示例预注册配置**，不是普遍统计定理、显著性阈值或检验功效保证。实际取值应根据实验目标、独立重复数和可检测效应制定。指标没有非负域（例如中心化 program score）时不应套用 `max_negative_fraction`；`output_support` 检查仍应说明正确的域。

所有已声明的 ID/OOD 轴必须分别通过，不允许用 ID 的改善掩盖 OOD 的失败。相对效应的参考均值为零时返回 `insufficient`，需预先指定绝对效应阈值。阈值为零也要求严格改善，打平不视作支持性证据。

## evidence 格式

科学 evidence 需要：

- `level = "unit_rows_with_artifact_manifest"`；仅上传总结报告必须标记 `report_summary_only`，不能伪装为逐单位证据。
- `hashes`：`protocol_sha256`、`candidate_sha256`、`split_sha256`、`train_data_sha256`、`preprocess_sha256`。协议用 `canonical_digest(protocol)`，候选代码用 `candidate_digest(directory)`。未知哈希就缺省，不能填造。
- `artifact_manifest`：artifact ID/相对路径到 SHA-256 的映射。
- `checks`：每项 `status`、`artifact`、可选 `reason`。基础检查为 `split_isolation`、`train_only_preprocessing`、`metric_definition`、`output_support`。可通过 protocol 的 `required_checks` 扩展；只有声明概率区间/校准要求时才要求 `calibration`。
- `paired_rows`：每行包含 `comparison_id`、`candidate_arm`、`reference_arm`、`metric`、`dataset_id`、`cluster_id`、`unit_id`、`condition_id`、`training_seed`、`sampling_repeat`、`axis`、`split="test"`、`candidate_score`、`reference_score`。
- 声明支持域阈值时，提交 `support.negative_fraction`。统计应来自原始预测，不能隐瞒裁剪步骤。

`cluster_id` 是实际独立单元，例如共享 donor/pool 的连通分量；`unit_id` 是它内部的供体或切片。均值计算顺序为：采样重复 → 训练种子 → 评价轴 → 条件 → 单元 → 独立 cluster。各层等权，防止更多抽样重复或某个大培养分量的细胞数主导结果。每个轴也会单独评估。

本工具不计算默认 p 值或置信区间；可将预注册的 cluster bootstrap、效应稳定性或校准检验作为 `required_checks` 的可追踪证据。不能用种子替代独立生物学重复。

未见 action 需要 `action_design` 下的 `train_action_ids`、`test_action_ids`、`reference_action_ids`（无参考时显式空数组）和 `observed_intervention_endpoints=true`。参考 action 可以共享，测试 active action 必须从训练中留出。参考集合也用来排除“PBS + 一个 active 条件”伪装成多干预证据。Parse 单 active 条件无法通过该 claim。参考 action 的身份共享不代表允许物理细胞、样本或培养单元泄漏，仍需 `split_isolation` 独立审查。

## 结果状态

- `passed`：已提交证据满足预注册条件；保留独立审查限制。
- `failed`：实际提供的评分、对照或支持域检查未达到条件。
- `blocked`：协议绑定错误、重复或非 test 行、action 泄漏、非法身份/格式等使当前评估无效。
- `insufficient`：缺原始单位评分、缺哈希或 artifact、独立单位不足、缺必要对照等。

输出逐项理由、逐独立单位差、各轴汇总、protocol/evidence 哈希。若同时存在多种问题，顶层优先级为 blocked → failed → insufficient → passed；完整原因仍全部保留。

## staging 与晋升

```bash
# 只评估，退出码 0 表示 passed，2 表示其他状态。
python promotion.py protocol.json evidence.json

# 默认 dry-run，无文件写入。
python promotion.py protocol.json evidence.json \
  --candidate research/candidate_module --staging-root staging --name candidate_v1

# 明确执行复制，仍不会覆盖 src 或已有 staging 结果。
python promotion.py protocol.json evidence.json \
  --candidate research/candidate_module --staging-root staging --name candidate_v1 --copy
```

staging 要求 gate 通过、候选目录哈希与已评估候选一致、目录不含符号链接、目标不存在，且目标路径不能处于 `src` 下。复制后重新校验哈希。即使工程 claim 通过，科学模块仍应默认关闭；其 `prediction` / `mechanism_reuse` 证据状态需要独立记录。

本轮已上传的 R2 报告不能为全新机制候选提供 candidate hash、训练 manifest 或对应机制对照，所以它本身不会产生可晋升科学模块的 `passed`。

## 已运行验证

```bash
python LatentCellWorld_src_R3/validate.py
```

20 项测试覆盖独立单位计数、seed/重复/培养池伪重复、科学 claim 与工程 claim 分离、缺失证据、协议与指标绑定、机制对照、单 active action、参考条件共享与 active action 隔离、ID/OOD 分开、支持域、校准声明、重复 test 行、零参考指标、非法因果声明和 staging 防覆写。

候选摘要忽略 Python 自动生成的 __pycache__、.pyc 和 .pyo，staging 同样排除它们；其余常规文件的路径与字节全部进入摘要。
