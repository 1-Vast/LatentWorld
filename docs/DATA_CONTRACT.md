# LatentCellWorld v5 数据契约

本文件对应当前 `src/world/data.py`、`adapters.py`、`provenance.py` 与训练入口的实际行为。数据准备操作、H5AD manifest、Tahoe 行解析和化学特征生成见 [PREPARATION.md](PREPARATION.md)。两份文档的分工是：本文规定进入模型的数组与阶段约束；PREPARATION 说明如何从本地观测文件构建这些数组。

**一个 record 是一个有明确实验来源的细胞或 spot 群体。** Endpoint 的 source 与 target 是独立观测群体，不要求细胞数相等，不构造逐细胞纵向配对。模型学习指定 `endpoint_label` 下的条件分布；固定终点记录按 endpoint_label 解释。用于共享转移的时间信息由轨迹记录按实际小时及其可用性另行提供。

## 1. 文件格式、维度与身份层级

支持压缩 `.npz`，或一个字段一个 `<field>.npy` 的目录。均以 `allow_pickle=False` 读取；目录模式使用只读 memory map。字符串使用 NumPy Unicode dtype，不能使用 Python object 数组。所有名称向量必须非空，特征名称必须唯一且保持固定顺序。

| 符号 | 含义 |
|---|---|
| `B` | population records 数量；不是独立生物重复数 |
| `N`、`M` | 每行 source、target 的存储槽位数，可不同；用 valid mask 区分填充 |
| `G` | 固定、有序的 gene universe 大小 |
| `C`、`P` | 样本 context 与真正同细胞配对组学的特征数 |
| `K` | 固定 program 坐标数 |
| `F_b` | 第 `b` 个 action block 的特征数 |

必须区分以下身份：`group_id` 是独立生物学分组，`source_id/target_id` 是群体观测身份，`source_sample_id/target_sample_id` 是原实验物理样本身份，`condition_id` 是处理语义身份。同一 control 复制到多条候选记录不会产生新的生物学重复；重新命名 population 也不会改变 sample、donor 或 section 的身份。

## 2. 三种 archive 共用的 source 字段

| 字段 | dtype / shape | 约束与含义 |
|---|---|---|
| `source_x` | float `[B,N,G]` | `log1p_normalized` RNA；已测位置必须有限 |
| `source_valid` | bool `[B,N]` | 真实节点；每行至少一个 True |
| `source_observed` | bool `[B,N,G]` 或 `[B,G]` | 实际测量面板，不是是否非零；紧凑 `[B,G]` 读取时只为请求行展开 |
| `feature_names` | Unicode `[G]` | 固定、唯一、有序的基因 ID |
| `expression_unit` | Unicode scalar | 必须精确为 `log1p_normalized` |
| `normalization_target_sum` | 正有限数值 scalar | 例如 `10000`；v5 adapter 总是写入，并参与 schema 匹配 |
| `observation_unit` | Unicode scalar | `cell` 或 `spot`，参与 schema 匹配 |
| `species` | 非空 Unicode scalar | 明确物种标识，参与 schema 匹配 |

`Archive` 为读取旧数据而允许缺少后三个元数据项：分别记为 `None`、`cell`、`unspecified`。这是兼容行为，不表示它已经验证旧数据的单位或物种。新建 manifest 必须显式填写 observation unit 和 species；实际数据不应使用合成示例的 `species="abstract"`。

### 2.1 已测零、未测与归一化

真实测得零：`x=0, observed=True`。未测基因：`observed=False`，数值可为 NaN；adapter 使用 NaN。填充节点的 observed 必须全 False。每个有效节点至少观测一个基因。模型会把未测位置在计算中置零并保留 mask，**这个计算占位值不代表观测到零表达**。

对于 raw counts，adapter 执行：

\[
 x_{ig}=\log\left(1+s\frac{c_{ig}}{\sum_{h\in\mathcal M_i}c_{ih}}\right),
\]

其中 `s=normalization_target_sum`，`M_i` 是该细胞完整实际测量 RNA 面板。分母必须在输出基因选择之前计算；输出只选 2,000 个基因不意味着只用这 2,000 个基因求 library size。未知 assay panel 不可用非零项集合代替。零 library、负计数或非整数 raw counts 在 adapter 中拒绝。

已归一化 H5AD 必须声明同一 target sum，以及 `denominator="all_measured_rna"`；adapter 不会再次 log 或猜测换算。仅写 `log1p_normalized` 无法区分 target sum 1e4 与 1e6，因此两者不能混用。这个归一化规则仍不保证不同 targeted panels 与全转录组在生物学上可直接交换。

## 3. Static archive 与实验划分

Static 在共用 source 字段上增加：

| 字段 | shape | 约束 |
|---|---|---|
| `split` | Unicode `[B]` | 必须同时含 `train`、`val`、`test`，不能含其他角色 |
| `group_id` | Unicode `[B]` | 同一 group 只能属于一个 split |
| `source_id` | Unicode `[B]` | 同一 population 只能属于一个 split 和一个 group |

Static 不得包含任何 `target_*`、`action_*` 字段或 `intensity/active`。可以有真实坐标、配对组学、背景 context 与固定 programs。

**先按真实实验单位划分，再选择特征和拟合统计量。** Adapter 的 `train_variance` 仅从 train source 的已测表达选择基因；不使用 target、val 或 test。正式跨阶段流程应在静态训练阶段确定并导出 `feature_names`，后续 endpoint/query 显式复用，不能各自重新选基因。Context scaler、外部 feature vocabulary、program 定义也必须冻结并保留来源。

`B` 个记录并不等于 `B` 个独立重复。来自一个 donor、section 或 control 的多个 patch/细胞子集必须保留同一独立分组；不能按细胞随机拆分产生看似独立的 train/val/test。

## 4. 源空间图、目标空间图与完整 patch

| 字段 | shape | 用途 |
|---|---|---|
| `coords` | float `[B,N,2]` 或 `[B,N,3]` | 实测 source 坐标 |
| `coord_valid` | bool `[B,N]` | 该节点有真实 source 坐标 |
| `coordinate_unit` | Unicode scalar | 坐标单位；同一 archive 使用一致含义 |
| `target_coords` | `[B,M,2]` 或 `[B,M,3]`，推荐 float | 仅 endpoint：实测 target 坐标，属于监督观测 |
| `target_coord_valid` | bool `[B,M]` | 仅 endpoint：实测 target 坐标 mask |

Source 和 target 分别建图，不通过行号、最近邻或 latent 匹配假装它们是同一批细胞。`target_coords` 不进入 source 编码器，query 不允许提供它。一个图仅覆盖一个 record 内的实测 patch，不跨 section 或 record 连边。

对任一空间行，坐标 mask 必须覆盖所有有效节点；非空间行全部 False。不能只给一个 population 的部分有效细胞坐标以构造不完整图。有效坐标必须有限。`coord_valid` 缺省时，读取器兼容地认为全部有效 source 节点有坐标；target 对应字段同理。新转换应总是输出显式 mask。

一个空间 patch 内所有有效节点必须具有相同 measured gene panel。训练/预测的 `cap` 若小于任何空间 patch 的有效节点数，会拒绝随机截断。应预先在同 section 上构建完整、紧凑、可审计的 patch，并保持整个 section/animal 的 split 一致。非空间 RNA 群体允许无放回抽样。

H5AD adapter 只接受明确的 `micrometer`、`pixel`、`array_index`，要求原始 section 身份与 `complete_spatial_patch=true`。底层 `Archive` 还接受 `abstract` 或缺省 `unspecified` 以支持合成测试/旧输入；这不构成真实空间数据的准入证据。Reader 不会换算像素尺寸，也不会从表达推断坐标。Source/target 的单位一致性由 adapter 检查；绕过 adapter 时必须自行保证。

Visium 的 spot 混合表达使用 `observation_unit="spot"`。它不能与 `cell` archive 使用同一个 schema 来宣称单细胞机制。空间预测保留 source 拓扑，不生成细胞迁移、增殖或新的组织几何。

## 5. Context 与真正配对组学

| 字段组 | shapes | 语义 |
|---|---|---|
| `context_x/context_mask/context_names` | float `[B,C]`、bool `[B,C]`、Unicode `[C]` | 在预测终点前已经可用的样本背景 |
| `paired_x/paired_mask/paired_names` | float `[B,N,P]`、bool `[B,N,P]`、Unicode `[P]` | 与 source RNA 同细胞、同索引的实测组学视图 |

每组要么三个字段都存在，要么都不存在；已测位置必须有限，名称唯一且固定。未知值使用 False mask。不要把不存在的蛋白、ATAC 或靶点测量填写为已观测零。

非配对 RNA/ATAC、RNA/蛋白或不同切片不能直接写成 `paired_x`。Adapter 的 obsm 配对入口要求 `same_cell=true`；它不能验证人为伪造的配对声明，也不实现跨文件配对恢复。Context/action 不得含目标 RNA、处理后响应、held-out DEGs 或其他待预测结果。Manifest 使用 context 时必须声明 `context_available_before_endpoint=true`。

若静态预训练有 paired schema，而 endpoint/query 缺少该模态，可在 manifest 顶层声明同样的 `paired_names`，生成同维度全 False 的 paired mask。这样保留结构一致性，不创造配对观测；feature order 必须一致。Context 同理须保持固定 schema 并显式缺失，不能在后续阶段改变维度。

## 6. 固定 program 坐标、覆盖率与缺失语义

| 字段 | shape | 约束 |
|---|---|---|
| `program_matrix` | float `[G,K]` | 有限、可有符号、可重叠；每列绝对权重和大于零 |
| `program_names` | Unicode `[K]` | 非空、唯一、有序 |
| `program_source` | Unicode scalar | 固定先验的来源与版本声明 |
| `gene_groups` | integer `[G]`，可选 | 编码器计算分组；模型要求从 0 连续编号且所有组非空 |

`program_matrix` 提供时需要相应 names/source。模型要求 program 数与编码器 groups 数相同；组数不能超过基因数，anchored latent 还需容纳 program 坐标和剩余 learned coordinates。计算分组和生物学 program 是不同概念：前者用于 RNA token 分组，后者可通过外部矩阵定义为有符号、重叠的先验。

没有外部矩阵时，模型把 `gene_groups` 转成 one-hot program；未提供 gene_groups 则按 gene index 自动分组。这些是 `computational_groups_not_curated_pathways`，不能称为已知通路或已鉴定的调控因子。

令 `A[g,k]` 为固定 program 权重，`m[i,g]` 为观测 mask，`z[i,g]` 为以静态 train GeneStats 标准化的 log 表达，实际计算为：

\[
 a_{ik}=\frac{\sum_g m_{ig}A_{gk}z_{ig}}{\sum_g m_{ig}|A_{gk}|},\qquad
 r_{ik}=\frac{\sum_g m_{ig}|A_{gk}|}{\sum_g|A_{gk}|}.
\]

`r` 是覆盖率。分母为零时程序数值置零，但 program mask 为 False；这只是数值占位。静态预训练可保留完全缺失 program，并使用缺失 mask。**Anchored endpoint 训练不允许任一有效 source/target 节点存在完全未测 program**：训练入口审计所有 endpoint 行，低层 endpoint 和 spatial endpoint losses 也会拒绝，以免将未测 program 当作真实零目标监督。

部分覆盖 `0<r<1` 可通过当前实现，但此时 `a` 只是实测基因子集的加权统计，不是完整 pathway activity。Checkpoint 的 `program_support_audit` 记录最低覆盖率。跨 panel 比较须另做稳健性验证；达到最低非零覆盖不等于机制可靠。应在训练前根据拟使用的 assay panels 冻结共同可测的 program schema，不能在观察 target 效应后挑选 programs。

同一覆盖准入也适用于 anchored 模型的 `predict/spatial/screen` 入口：query source 的每个有效节点必须对每个 program 有非零已测权重支持。Query 只有 source，不需要也不允许加入 target 来补足覆盖。通过 archive 的通用 shape/schema 检查不等于通过 checkpoint 对应的 program 准入；完全缺失 program 只在静态表示预训练中保留。

Manifest 支持内嵌矩阵或 `program_file`。后者为含 `program_matrix/program_names/program_source/feature_names` 的 NPZ，基因顺序必须与 archive 完全一致。若先使用训练内选基因，先导出固定 feature_names 再对齐先验。Schema 的 `program_signature` 对矩阵的 float32 字节、names 和 source 求 hash，不能只凭同一个 program 名称就交换不同权重。

## 7. Endpoint archive：固定终点群体监督

Endpoint 包含 source、实验划分和可选视图，另加：

| 字段 | shape | 约束与含义 |
|---|---|---|
| `target_x` | float `[B,M,G]` | 实测 endpoint RNA，监督使用 |
| `target_valid` | bool `[B,M]` | 每行至少一个有效 target 节点 |
| `target_observed` | bool `[B,M,G]` 或 `[B,G]` | 实测 target panel |
| `target_id` | Unicode `[B]` | 真实 target population 身份 |
| `source_kind` | Unicode scalar | `pretreatment` 或 `contemporaneous_control` |
| `endpoint_label` | Unicode scalar | 确切实验观察协议，如固定 24 h 处理终点 |
| `protocol` | Unicode scalar | `group/cold_condition/cold_family/cold_context/joint` |
| `condition_id/family_id/background_id` | 各 Unicode `[B]` | 冷划分与审计元数据；不作 learned ID embeddings |

每行所有有效 source 与 target 节点必须具有**相同测量面板**，否则 assay 差异可能被当成处理效应。不同 record 可以有不同 panel，但仍受 program 覆盖和训练基因覆盖约束。Source/target population 身份的合并注册表也要求同一身份只属于一个 split/group。

一个 archive 只有一种 source_kind 和 endpoint_label：

- `pretreatment`：source 为真实处理前群体，需学习未处理也会发生的终点漂移。`fit` 要求 train split 至少一条真实 inactive untreated endpoint row；缺少时拒绝。Null action 不能凭模型假设变成恒等映射。
- `contemporaneous_control`：source 为终点同期的真实对照群体。它不能被改称处理前测量。训练可将 source 群体用于 null/control 分布校准；这不是观测到同一细胞未来。

### 7.1 Action blocks、剂量和已知背景

| 字段 | shape | 约束 |
|---|---|---|
| `action_version` | Unicode scalar | 描述符构建与词表的固定版本 |
| `action_<name>_x` | float `[B,F_b]` | 在 endpoint 前可知的数值描述符 |
| `action_<name>_mask` | bool `[B,F_b]` | 描述符可用性；已测位置有限 |
| `action_<name>_names` | Unicode `[F_b]` | 固定、有序、唯一特征名 |
| `intensity` | float `[B]` | 已记录的非负强度，必须有限 |
| `active` | bool `[B]` | 真正处理或 inactive/null，不由剂量猜测 |
| `dose_unit` | Unicode scalar | `uM/abstract/relative/ng_per_mL`；旧输入缺省 `abstract` |

至少一个 action block；每条 active row 至少有一个已观测描述符。Inactive 行的 intensity 必须为零，其 action 内容和 intensity 不参与 active 条件效应。Active 的零强度在数值契约上允许，但不会自动变为 inactive；生物含义必须由实验设计解释。未知剂量不能用 inactive 或零剂量冒充。

药物化学结构、独立靶点证据、处理前背景可用于 action/context；不能使用 held-out 响应签名。`uM` 与 `ng_per_mL` 不自动换算，缺少分子量或制剂信息时不得猜测。Tahoe adapter 对显式单一化合物的 nM/uM/mM/M 规范到 uM，具体规则见 PREPARATION。

### 7.2 冷划分规则

| protocol | 额外跨 split 隔离要求 |
|---|---|
| `group` | 所有通用 group/population/物理身份要求 |
| `cold_condition` | active rows 的 condition_id；active 描述符精确别名 |
| `cold_family` | active rows 的 condition_id 与 family_id；active 描述符精确别名 |
| `cold_context` | 所有 rows 的 background_id |
| `joint` | 上述 condition、family、background 与 active 描述符要求 |

`vehicle` 的语义 condition/family 可跨 split，共享的**物理 control sample** 始终不能跨 split。精确描述符别名检查使用各 action block 的 mask 和已测值，不包含 intensity，因此同一药物换剂量不能绕过 cold-condition。该检查只发现精确别名，不等于已完成近邻结构、scaffold、MOA 或数据仓库重复审计。

## 8. Query archive 与候选比较

Query 需要共用 source 字段、endpoint 的 action 字段、`source_kind` 和 `endpoint_label`；它不包含 target 或训练 split/group。Schema 必须与 endpoint checkpoint 一致。

当前读取器的 query 白名单为：

- Source：`source_x/source_valid/source_observed/feature_names/expression_unit`，以及 `observation_unit/species/normalization_target_sum`。
- 空间和可选视图：`coords/coord_valid/coordinate_unit`、完整 `context_*` 和 `paired_*` 三字段组。
- 固定先验：`program_matrix/program_names/program_source/gene_groups`。
- Action：`source_kind/endpoint_label/active/intensity/dose_unit/action_version`，以及实际声明的各个 `action_<name>_x/mask/names`。
- 日程可提供处理事件 `event`、本段实际时长 `elapsed_hours` 和起始时钟 `source_time_hours`。连续施用的动作以 `trajectory_id` 和从零开始的 `step_index` 标明顺序。
- 可选识别与支持域元数据：`query_id/condition_id/family_id/background_id`。
- 可选来源元数据：`source_sample_id/control_id/dataset_id/release/source_url/license/source_id/donor_id/section_id`。

`target_x`、`target_id`、`target_coords`、`split`、`group_id` 和任意额外字段会被拒绝。准备 query 时，adapter 将起点的 `dataset_id`、`source_sample_id` 及显式声明的 `source_id` 写入归档，详细来源保存在 sidecar。直接提供这些标识时，可用整个归档共用的文本或每行一个的文本向量。`query_id/condition_id/family_id/background_id` 采用每行一个的非空 Unicode 向量。

单段终点使用 `predict`、`spatial` 或 `screen`。如果一次查询中有任一条轨迹包含两段或更多动作，使用 `rollout` 和转移检查点。该入口只编码起点一次，并将第一段预测出的群体交给第二段。每条轨迹只有一步的查询仍可用于固定终点预测。

`screen` 在共同背景、相同起点观测和时间条件内排名。观测签名包括 RNA 及其掩码、可选配对观测、背景协变量和坐标；提供来源标识时也用于分组。起始时钟未知和已知零小时分开，同一起点的 24 小时和 48 小时终点也分开。记录中的 `source_time_hours` 和 `elapsed_hours` 以小时表示，缺失为 JSON `null`。在同一组内可以比较不同药物或剂量。每一名次衡量预先指定的转录目标，功能效应另用实测终点评价。H5AD adapter 的 source 抽样种子依赖真实输入、sample、selector、panel、cap 与全局 seed，不依赖候选 action 或 manifest 行顺序。

Archive 的 query provenance 状态为 `query_no_training_split`，它不证明 query 是独立 held-out 实验。合法推理可以使用已见背景；需要宣称泛化能力时，应使用 endpoint 的验证/测试协议及独立审计。输出是固定终点分布生成与候选排序；当前 predict/screen 把逆标准化的 log 表达裁剪到非负，不输出 raw count，也不把零裁剪视为真实计数似然建模。

筛选中的 `predicted_cell_score_sd` 是模型在 common-noise coupling 下生成的 treated-control contrast score 离散度；非配对群体数据不能据此识别真实同细胞药效异质性。Monte Carlo standard error 按各次独立 repeat 的 ensemble 平均 score 计算，描述有限采样误差，不包含全部模型误差、数据噪声或分布外不确定性。

## 9. 物理身份审计：数组与 sidecar 的边界

对 static/endpoint，建议完整保留以下 `[B]` Unicode provenance arrays；v5 adapter 会写入存在的字段：

| 字段组 | 用途 |
|---|---|
| `source_dataset_id/target_dataset_id` | 实验数据集与 release 的命名空间 |
| `source_sample_id/target_sample_id` | 原始物理样本、well 或独立采样群体 |
| `source_donor_id/target_donor_id` | 原始 donor/animal 身份，可缺失但不能编造 |
| `source_section_id/target_section_id` | 原始 section 身份 |
| `control_id` | 原始物理 control 身份，不是字符串 `vehicle` 的语义别名 |

Adapter 分两次审计：读表达前用 `validate_manifest` 验证声明；读取 H5AD 后用实际 sample/donor/section 信息和选中 cell IDs 做 `audit_provenance`。同一物理 sample/control、donor、section 或实际 cell 跨 split，或被放入不同 group，都会拒绝。Endpoint 的 source 与 target 实际 cell 集合有交集也会拒绝，避免伪造纵向监督。相同 split/group 内复用 source/control 是允许的，但不会增加独立样本量。

物理 sample、donor、section 的审计身份是 `(dataset_id, original_id)`。若同一实验被多个仓库镜像，必须先统一命名空间或显式查重；不能通过改 dataset_id 逃避重复。实际 cell IDs 在 sidecar 中保留。底层 `Archive` hook 只读取数组里的身份，**不会自动读取 sidecar 或重新打开 H5AD 验证 cell IDs**。

缺少 `source_sample_id` 的旧 archive 标记为 `legacy_unverified_physical_identity`；程序仍可能读取它，但不能宣称已完成物理独立性审计。提供 source sample 后，endpoint 也必须有相应 target sample。Role dataset ID 缺失时，hook 使用逐行 `study_id` 或 `unspecified` 作为回退；新文件应直接提供明确 role dataset IDs。Cell line 不是 donor；不要把同一癌细胞系填写为必须整体隔离的 donor 身份。

这些验证检查元数据的一致性，不能认证上游声明真伪。真实原始 accession、release、采样设计、重复身份和跨仓库去重仍需保留可核查证据。

## 10. 跨阶段 schema、统计量和冻结训练

### 10.1 Exact schema

静态 representation checkpoint 与 endpoint 输入必须精确匹配：

```text
feature_names
expression_unit
observation_unit
species
normalization_target_sum
context_names
paired_names
program_signature
```

Endpoint checkpoint 与 query/evaluation 还匹配：

```text
action_names                 # block -> ordered feature names
action_version
source_kind
endpoint_label
dose_unit
```

名称、顺序和归一化 target sum 都有意义。`gene_groups` 不属于上面字典；endpoint `fit` 若显式提供它，会另行与 parent checkpoint 检查。推理模型使用 checkpoint 保存的分组，query 中填写新的 gene_groups 不会重新配置模型；不可在不同阶段重新分组。`coordinate_unit` 和 `protocol` 当前不属于 schema fingerprint：protocol 在 endpoint/checkpoint 另行记录，坐标单位须由准备与实验协议保证。不要据 schema equality 宣称整个实验设计已相同。

### 10.2 训练顺序与泄漏边界

1. 准备静态 archive，固定 splits、gene/context/paired/program schema；在 static train 的已测 source 表达上拟合 `GeneStats`。
2. 运行 `pretrain`，用 train 优化、val 选 checkpoint，并在静态训练数据上校准 latent。只可通过这种 representation 阶段生成 endpoint 的 parent。
3. 准备 endpoint，复用完全相同的 schema。`fit` 加载 parent 的 GeneStats，不在 endpoint target 或 val/test 上重新拟合均值和标准差。
4. Endpoint 阶段冻结 RNA encoder 和 decoder，沿用预训练坐标，训练 action encoder、transition 与生成模块。加载历史 `lcwm.world.v5` 权重时自动跳过已退役的 EMA 教师和掩码 token 预测头，严格校验在用模块的参数。
5. 使用相同 schema 的 query 做预测；用独立 endpoint test 做效果评估。不能通过 query 的目标缺失来替代独立测试。

任何 downstream 已观测基因都必须在 static train 的 GeneStats 中至少出现一次；否则 transform 报错。固定 feature_names 里留一个从未训练过的基因不能获得预测能力。静态 train **及用于选模型的 val** 群体/分组不得与 endpoint val/test 的 source 或 target 交叉；训练入口也比较已保存的物理 sample/donor/section 身份。预训练没有用目标标签不代表可以忽略这种严格 inductive 协议。

`spatial_endpoint_weight>0` 时还要求 anchored programs、source 和 target 两套真实完整坐标、每行各至少两个有效节点，并且不能同时使用空间 `off/shuffle` 消融。仅有静态空间预训练加解离 RNA endpoint 不满足这一空间监督准入。未获得空间 endpoint 监督的空间反事实分支只可显式作为 experimental hypothesis generation；静态空间拟合不证明细胞间因果效应已识别。

Checkpoint 格式为 `lcwm.world.v5`，读取采用 `torch.load(..., weights_only=True)`。旧版权重不被自动转换成 v5 世界模型。旧 archive 只有满足当前字段、mask、schema 和审计要求才可使用；应补齐可证实的元数据并重新训练，不把旧时序字段 flatten 成假的 source-target 对。

## 11. 可复现准备与运行边界

在项目根目录，先把模板改为真实本地路径、原始样本/分组和冻结特征定义：

```bash
python main.py prepare --manifest examples/manifest_static.json --out prepared/static
python main.py prepare --manifest examples/manifest_endpoint.json --out prepared/endpoint
python main.py audit --data prepared/static --kind static
python main.py audit --data prepared/endpoint --kind endpoint
python main.py pretrain --data prepared/static --out runs/representation.pt --cap 256
python main.py fit --data prepared/endpoint --parent runs/representation.pt --out runs/endpoint.pt --cap 256
```

这里 `cap=256` 仅示意，必须不小于每个空间 patch 的有效节点数，并按设备内存和研究方案调整训练配置。模板不是已经下载的真实训练集；详见 [manifest_static.json](../examples/manifest_static.json)、[manifest_endpoint.json](../examples/manifest_endpoint.json) 和 [PREPARATION.md](PREPARATION.md)。

NPY 目录使训练时可 mmap，cloud 验证按小块读取，统计量与训练按行/批处理；NPZ 会在读取时加载其数组。当前 H5AD 转换器先对 population 设 cap，但会在写出前把全部转换结果数组保存在内存。项目不交付全 atlas 的 sparse streaming、跨 shard 全局调度或分布式加载；千万级数据应先制定外部存储/分片与跨片审计方案。不能把现有分片单独验证等同于整个数据集的独立性验证。

上述契约保证可检查的数据格式、mask、单位和阶段边界。它不保证任意跨 panel、跨物种、跨组织或跨平台迁移有效，也不替代真实数据的效果、误差和支持域验证。

## 轨迹评价用的物理板与处理臂

在 endpoint manifest 的每个观测行可提供字符串 `evaluation_plate_id`，代表真实物理培养板；同板有多个处理臂时，可同时提供 `evaluation_arm_id`。转换器将它们保存为逐行文本数组。行里缺省的标签存为空串。时长从被评估的首段读取。两个字段仅供离线评分，训练或预测不读取这些标签。

`evaluate-rollout` 的 `first_leg_change` 用同背景、同条件、同动作和相同已知时长的训练观测估计首段共同位移。提供物理板号时，还能在板、处理臂（如已提供）、首段协议和观测面板内分别中心化实测及预测变化。报告列出可比较的分层和物理起点数。缺少板号、分层内不足两个不同起点或实测方差为零时，板内 R² 为空。其他有覆盖的首段指标仍可计算。

两步及更长轨迹还会得到 `measured_restart_control`。它在其他独立来源中寻找能匹配前段协议、时长、背景、测量面板和中态几何条件的实测群体，固定第二段模型评分。只有两个动作在同一实测中态处分支时，才对它们的差单独计分。每项报告包含匹配数。独立功能终点的输入与指标见[功能决策评价](DECISION_EVALUATION.md)。

### 同一动作差在两个留出群体中是否相同

`horizons[h].branches.population_interaction` 先在各群体内计算同一对动作方案的有符号 RNA 差，再比较两个群体各自的差。仅末段动作不同的结果可在 `branches.last_action_after_shared_prefix.population_interaction` 中查看。两组须匹配背景、起始时钟、各段已知时长与有序动作方案。每个基因须在每组至少一个可用起点的两个处理臂都有观测。先在每个起点内按不同的实测终点对平均，再按起点平均得到该组的响应差。最后在两组共有的基因上计算 RMSE，依次按对照群体、协议和本群体等权汇总。

`open_rmse` 用模型预测的群体间差异评分，`zero_interaction_rmse` 假设两组具有相同的动作响应差。另报独立群体数、可比协议数和群体对×协议数。一对群体参与多个协议时会产生多项比较。没有可比群体对时，两个 RMSE 都返回空值。

### 在实测 RNA 空间检查每一步

`evaluate-rollout` 在每个跨度的 `horizons[h].observed_dynamics` 给出两种对照。`interval` 比较本段的解码位移与本段实测位移，`from_origin` 比较从第一个起点累计到当前终点的两种位移。设群体读出为有效细胞逐个解码再求均值，记作 `R(z)`。第二段的预测变化是 `R(预测中态推进后的终态) − R(预测中态)`，与同一段的实测终态 RNA 减实测中态 RNA 比较。首段的两种对照重合。

每个对照同时报告以下指标。误差在训练尺度标准化后的表达空间计算。每条轨迹只计真实两端共同测得的基因；实测均值取原始归档的全部有效细胞，模型的起点细胞数可受 `--cap` 限制。

| 指标 | 读法 |
|---|---|
| `start_rmse`、`endpoint_rmse` | 预测读出与对应实测群体在段首和段末的绝对误差。第二段的段首读数来自预测中态。 |
| `displacement_rmse` | 预测位移与实测位移之间的 RMSE。将预测位移加回实测段首再评分，代数上会得到同一数值。 |
| `direction_cosine` | 两个位移向量的方向余弦。任一向量为零时没有可定义的方向。 |
| `amplitude_ratio` | 预测位移范数除以实测位移范数。1 表示幅度相同；实测位移为零时该比值无定义。 |

每项指标包含 `group_macro`（先在组内平均，再给独立组等权）、`paths`、`origins`、`groups`。无有效数值时返回 `null` 和相应覆盖数。报告中的 `rows[].observed_dynamics` 可追溯到单个前缀和共同基因数。轨迹的中间观测只进入这些评分及另列的实测重启对照。局部速度或细胞谱系需要其他测量支持。

```bash
lcwm evaluate-rollout --data edges.npz --checkpoint base.pt --split test --out rollout-scores.json
```
