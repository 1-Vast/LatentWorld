# 真实数据准备：H5AD、Tahoe 行与化学 action

本模块把**已有且经过来源核查的本地数据**转成训练 archive。它不下载数据，不恢复未知配对，不推断空间坐标，也不通过随机拆细胞制造独立实验。本文是可执行接口说明；数据集选择、许可和研究结论边界见分阶段数据调研文档。

## 1. 环境与最短调用

核心训练依赖 NumPy/PyTorch；转换需要 `anndata`、`h5py` 和 `scipy`；化学结构需要 `rdkit`。所有这些模块按需导入，不连接外部服务。

```bash
python -m pip install anndata h5py scipy rdkit
```

在项目根目录执行：

```python
from src.world.adapters import prepare_archive

receipt = prepare_archive("examples/manifest_endpoint.json", "prepared/endpoint")
print(receipt)
```

输出路径以 `.npz` 结束时使用压缩 NPZ；其他路径保存为一个字段一个 `.npy` 的目录，供训练时 mmap 使用。已有输出路径会报错，防止覆盖已经冻结的数据。转换后调用 `Archive` 做数值、mask、panel、冷条件别名和 provenance 校验；旁边保存可审计的 provenance JSON，包括原 manifest、样本身份和实际选中的 cell IDs。

示例 manifest 是结构模板，必须改成实际本地 H5AD 路径、真实 sample IDs、实验分组、基因和 action。它们不包含或伪造真实研究数据。自动化测试另有能在几秒内运行的真实 H5AD 格式小 fixture：

```bash
python -m pytest -q tests/test_adapters_v5.py
```

## 2. Manifest 契约

顶层 `kind` 为 `static`、`endpoint` 或 `query`；`observation_unit` 必须明确为 `cell` 或 `spot`；`species` 必须显式。不同分辨率、物种或终点协议分别构建 archive，不用未标注的混合集合。

| 字段 | 含义 |
|---|---|
| `inputs` | 输入 H5AD 名称到字段声明的映射；路径相对 manifest 所在目录解析 |
| `feature_names` | 外部固定、唯一、有序的基因 ID 列表 |
| `feature_selection` | 与 `feature_names` 二选一；支持 `{"method":"train_variance","n_genes":2000,"min_observed_cells":2}` |
| `normalization_target_sum` | 默认 10000；raw counts 按完整实际测量 RNA library size 归一化再 `log1p` |
| `max_cells` | 每群体上限，默认 256；可由 source/target 中同名值覆盖 |
| `seed` | 非空间群体随机抽样种子，默认 0 |
| `rows` | 明确划分后的 population records，至少有 train/val/test；query 不含 split |
| `source_kind` | endpoint/query 必填，`pretreatment` 或 `contemporaneous_control` |
| `endpoint_label` | 一个确切实验终点协议；如 `sciPlex3_24h`，不是任意物理时间查询 |
| `protocol` | endpoint 的 `group/cold_condition/cold_family/cold_context/joint` |
| `action_version` | 外部描述符构建版本，须与 action NPZ 一致 |
| `dose_unit` | `uM`、`ng_per_mL`、`relative` 或 `abstract`；同 archive 不能混用 |
| `action_schema` | block→有序特征名；每 row 提供明确数值和 mask |
| `action_file` | 可替代 `action_schema`；离线特征 NPZ，每 row 提供 `action_row` 索引 |
| `context_names` | 可选固定背景特征名；使用时同时声明 `context_available_before_endpoint=true` |
| `paired_names` | 可选固定配对组学 schema；即使当前无 paired 观测，也输出全 missing 占位，方便沿用预训练 schema |
| `program_matrix` / `program_file` | 二选一的固定 gene→program 先验；绝不从 endpoint target 估计 |

`train_variance` 仅使用 **train source** 的已测表达，不使用任何 target 或 val/test 表达选择基因。它是简单的训练内 variance selection，不冒充跨 assay 稳健的 HVG 算法。对大规模、多 panel 数据，优先在外部冻结可解释的 feature schema，并保存来源与版本。

### 输入文件声明

```json
{
  "path": "../data/observations.h5ad",
  "dataset_id": "study_accession_and_release",
  "gene_id_column": "ensembl_id",
  "layer": "counts",
  "input_unit": "raw_counts",
  "rna_only": true,
  "full_measured_rna": true,
  "all_var_genes_measured": true,
  "sample_id_column": "sample_id",
  "donor_id_column": "donor_id"
}
```

- `gene_id_column="index"` 表示直接使用 `var_names`。重复或缺失基因 ID 被拒绝。
- `layer="X"` 读取 `adata.X`；其他值读取同名 `layers`。
- `sample_id_column` 与 `single_sample_id` 至少提供一个。前者读取真实 obs 字段，后者用于物理上只含一个样本的文件声明。Population 的 `sample_id` 必须与之相符。
- `rna_only=true` 明确表示计数矩阵仅含 RNA，不混入 ADT、控制探针或 ATAC features。
- raw counts 必须声明 `full_measured_rna=true`。这是一项需要上游核查的声明；程序不能从数值推断文件是否已经被截成 HVG。
- `all_var_genes_measured=true` 表示文件 var 中的每个基因都确实属于测量面板。对于零补齐的跨 panel 联合矩阵，改用明确 `measured_genes` 列表；也允许 population 覆盖该列表。
- 对 `log1p_normalized` 输入，必须附 `normalization={"target_sum":10000,"denominator":"all_measured_rna"}`，与顶层一致；也支持同义的 `normalization_target_sum` 和 `normalization_denominator` 输入字段。程序不会再次 log 或隐式重归一化。输出 archive 保存 `normalization_target_sum`，使 1e4 和 1e6 的 log1p 数据不会被当成相同 schema。

### Population 声明

```json
{
  "input": "rna",
  "sample_id": "original_control_well_01",
  "donor_id": "original_donor_01",
  "selector": {"sample_id": "original_control_well_01", "cell_type": ["B", "T"]}
}
```

`selector` 只接受 obs 列的字面值相等/属于列表，不执行 query 字符串。`{}` 表示整个已经声明为一个样本的输入选择；如果它实际跨多个 samples，将报错。也可用 `cell_ids` 的显式 obs_names 列表替代 selector；重复 ID 或不存在的 ID 被拒绝。

非空间 population 需要抽样时，抽样种子由输入路径、原始样本、选择条件、实际 panel、cap 和全局 seed 决定，与药物 action 和 manifest 行号无关。同一个 control/source 用于多个候选时，选中的源细胞完全一致；调整候选顺序不会把来源抽样噪声混入药物比较。若需要更换随机源群体，显式更改全局 seed 并把它作为重复实验记录。

每个 endpoint row 有 source、target、真实 group/split、两个 population IDs、condition/family/background IDs、`active` 和 dose/intensity。Source 与 target 可有不同细胞数；程序不会逐细胞配对。`source_id` 是 population provenance，**不是**原始物理 `sample_id` 的替代品。

## 3. 归一化与未测基因

假设一个细胞在完整测量 RNA 上有 100 counts，其中所选基因有 10 counts。目标总量 10000 时，该基因输出 `log1p(10/100*10000)`，不会因为只输出这一个基因就变成 `log1p(10000)`。

- 未输出的、但真实测量到的其他 RNA 基因仍进入 raw-count library denominator。
- panel 内缺少非零 sparse entry 表示测得零；`observed=True`。
- 外部 feature schema 中不属于此 panel 的基因输出 NaN，`observed=False`。
- endpoint source/target 的测量 panel 必须匹配；否则不同 assay 覆盖会被误解释为处理效应。
- 零 library、负计数、非整数“raw counts”被拒绝。它们需要显式 QC 或正确的输入单位，不能静默修正。

归一化只解决数值单位一致，不消除 panel-specific library composition bias。不同 targeted panels 与全转录组仍需要模型/实验层面的 domain 检验。

## 4. 空间与真正配对组学

空间输入增加：

```json
{
  "coordinates": {"obsm_key": "spatial", "unit": "micrometer"},
  "section_id_column": "section_id"
}
```

每个空间 population 还须声明原始 `section_id` 与 `complete_spatial_patch=true`。允许的真实单位为 `micrometer`、`pixel`、`array_index`；不猜测未知单位。空间 population 超过 `max_cells` 时拒绝随机删点：应在上游使用同 section 的完整紧凑 patch，并让该 section/animal 的所有 patch 属于同一 split。

Source 与 target 若各自有真实坐标，可分别输出 `coords` 与 `target_coords`；target 坐标只作为目标观测的元数据，不能输入 source 编码器。它们并不意味着 source/target 节点一一对应。Visium 的 `observation_unit=spot` 与 Xenium 的 `cell` 必须分开，禁止把 spot 混合表达解释为单细胞调控。

同细胞配对组学可声明：

```json
{
  "paired": {
    "obsm_key": "protein",
    "feature_names": ["CD3", "CD4"],
    "same_cell": true
  }
}
```

这是读取与所选 H5AD obs 同索引的真实 obsm 视图；可用 `mask_obsm_key` 读取明确的缺失 mask。未提供时由 finite 值确定观测情况。此转换器不从原始 ATAC fragments/peaks 生成 LSI，不恢复跨文件配对，也不对非配对 ATAC/蛋白做最近邻伪配对。

预训练有配对视图、药物终点只有 RNA 时，在后者顶层填入相同 `paired_names`；转换器创建同维度全 False 的 paired mask，不伪造观测。各输入实际提供的 paired feature order 必须与该声明完全一致。

固定 pathway/program 先验可从 `program_file` 读取。该 NPZ 必须含 `program_matrix[G,K]`、`program_names[K]`、`program_source` 标量和 `feature_names[G]`，并与 archive 基因顺序完全相等。小矩阵可直接写入 manifest 的 `program_matrix/program_names/program_source`，其行顺序来自显式 `feature_names`（或相同的 `program_feature_names`）。若用了训练内选基因，需要先导出并冻结 feature_names 再对齐先验；程序不猜测矩阵行意义。`gene_groups[G]` 也可作为明确有序的整数分组。来源应是冻结版本的知识或训练前预设模块，不能用 target DEGs 重新定义。

**Endpoint 的程序覆盖准入：**采用固定 program anchors 时，source 和 target 的每个有效节点必须对每个 program 至少测到一个有非零权重的基因；完全未测 program 不允许被当作 0 进入 latent mean/flow/spatial 监督。训练入口和低层 endpoint losses 均拒绝这种配置。应先基于所有计划使用的 assay panels 选择并冻结可测 program schema，再开始训练。静态表示预训练仍可保留完全缺失的 programs，使用观测 mask。部分覆盖的 program 数值只是测量子集的加权表达统计，不能解释为完整 pathway activity；checkpoint 审计会报告最低覆盖率。

Query 中可保留 `condition_id/family_id/background_id` 供候选分组和支持域审计；这些标识不是训练出来的 ID embeddings，也不包含待预测结果。

## 5. 物理身份与泄漏审计

`validate_manifest` 在表达转换之前检查声明；`audit_provenance` 使用 H5AD 实际选中细胞和元数据再次检查。硬错误包括：

- 同物理 sample/control、donor、section 或实际细胞跨 split；
- 通过新 `source_id` 重命名同 control，或同一物理身份被放入不同 `group_id`；
- endpoint source 与 target 使用同一批实测 cells，伪装纵向配对；
- cold-condition/family/context 协议与实际 ID 分布不一致。

一个 donor 的多个 samples 可以在同一 split、同一 donor group 中出现；cell line 不是 donor，不要把同一癌细胞系误填为需要全局独立的 donor 身份。各药物条件可共用同 split/group 中的独立 control population，但跨 split 的同 control 物理观测始终被拒绝。`vehicle` 这个**语义** condition/family 可以出现在各 split，必须使用各自独立的 control samples；仅 active rows 参与 condition/family 冷划分，cold-context 对所有行生效。

`audit_archive_provenance` 可用于读取 archive 后复查显式 provenance arrays。旧 archive 缺乏真实 sample IDs 时返回 `legacy_unverified_physical_identity`，不会冒称已验证生物学独立。任何程序仍不能鉴别上游伪造的 donor/sample 声明或未标记的跨仓库重复；正式实验必须保留原始 accession/release 和元数据审计。

## 6. Tahoe sparse row 安全解析

```python
from src.world.adapters import parse_tahoe_row

parsed = parse_tahoe_row(
    row={
        "genes": [1, 5, 7], "expressions": [-2, 10, 90],
        "drug": "compound_A", "sample": "sample_01",
        "BARCODE_SUB_LIB_ID": "cell_01", "cell_line_id": "line_01", "plate": "plate1"
    },
    token_to_gene={5: "ENSG_A", 6: "ENSG_B", 7: "ENSG_C"},
    measured_genes=["ENSG_A", "ENSG_B", "ENSG_C"],
    sample_metadata={"sample_01": {
        "drugname_drugconc": "[('compound_A', 100, 'nM')]",
        "sample": "sample_01", "plate": "plate1", "drug": "compound_A"
    }},
)
assert parsed["raw_library_size"] == 100
assert parsed["x"].tolist() == [10.0, 0.0, 90.0]
assert parsed["dose_um"] == 0.1
```

示例使用无生物含义的 token/gene 名仅演示数据格式。真实转换必须读取官方 gene metadata，不能用 cell 内出现的 token 集合冒充 measured gene universe。

- 第一项 CLS 在验证计数和求 library size **之前**移除。
- `drugname_drugconc` 使用 `ast.literal_eval`，不执行任意 Python。
- `nM/uM/µM/μM/mM/M` 与相应 mol/L 单位规范到 µM；未知、百分比、质量浓度拒绝猜测换算。
- compound、sample、plate 的 metadata join 不一致时报错；原 sample/replicate/plate 保留。
- `DMSO_TF` 标为 vehicle，强度为 0；active row 缺少 dose metadata 时返回 `dose_um=None`，不能把未知剂量改成 vehicle。
- 多成分 tuple 被拒绝，必须先设计保留各成分与各剂量的组合 action。
- 该函数是逐行 parser，不是对 95.6M cells 一次性 dense materialization。建议读取官方 Parquet 所需 shards/rows，把 raw sparse counts 与真实 obs 写成分片 H5AD，再用 population manifest。全量下载、跨 shard 去重与分布式 loader 不在本转换器中。

## 7. 化学结构、靶点与 action NPZ

```python
import numpy as np
from src.drug.chemistry import featurize_compounds

features = featurize_compounds(
    [
        {"smiles": "CCO", "targets": ["TARGET_A"]},
        {"smiles": "c1ccccc1", "targets": ["TARGET_B"], "known_absent_targets": ["TARGET_A"]},
        {"active": False},
    ],
    n_bits=2048, radius=2, target_vocabulary=["TARGET_A", "TARGET_B", "TARGET_C"],
)
np.savez_compressed("actions.npz", **features)
print(features["action_version"].item())
print(features["compound_id"].tolist())
print(features["family_id"].tolist())
```

上例只展示 schema，不是对示例分子的实际靶点声明。真实 targets 必须由事先冻结的证据表提供。

输出包括 `action_structure_x/mask/names`、可选 `action_targets_x/mask/names`、带 RDKit 版本的 `action_version`、canonical SMILES、compound hash、Murcko scaffold 和 family IDs。把确切 action_version 填入 manifest；每个 row 的 `action_row` 指向动作文件的对应行。

默认以最大有机 fragment 规范盐形式，保留电荷和立体化学；不自动中和或合并对映体。相同 canonical structure 能用于重复/别名审计。所有无环化合物的 Murcko scaffold 为空，保守归入 `murcko:acyclic`，避免把空串误当成不同 scaffold。Scaffold cold split 仍需检查近邻结构相似度，Murcko 并不保证化学独立。

无效 SMILES 报错，不返回静默全零 fingerprint。缺失结构仅在存在真实 target 证据时允许 active action。`targets=[...]` 只表示已知正证据：词表中其他 target 的 mask 仍为 False；明确 `known_absent_targets` 才成为已知负证据。只有 `target_coverage_complete=true` 的完整已测面板才允许未列出的 targets 被解释为负例。

这里不使用 LINCS/处理后 RNA/测试集效应来编码药物；加入这些特征前必须重新定义冷药物协议并排除监督泄漏。

## 8. 已验证和未覆盖部分

自动化 fixture 已覆盖 H5AD→NPZ/NPY、真实 paired-obsm、query 防未来字段、完整 library denominator、已测零/未测 mask、训练内选基因不受 held-out 表达影响、空间拒绝随机截断、source/control/donor 身份冲突、重复 cell、Tahoe CLS/安全剂量解析、化学身份/target mask。

这些是软件正确性检查。真实数据全量文件准入、空间 patch 设计、药物/剂量覆盖、实验效应和跨数据集性能仍需使用实际数据完成。转换器默认用 bounded populations 减少单个样本的内存需求，但会把转换后的全部 population arrays 保存在内存后再写出；千万级训练应按 manifest 分片，并在外层实现统一 split/schema 与跨片 provenance 审计。
