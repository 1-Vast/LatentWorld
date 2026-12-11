# 资产清单（实测 2026-12-08）

全部路径在远端主机 `connect.westd.seetacloud.com:18853`。`present` 均为本轮实际 `stat`/`sha256` 所见，不是照抄 v5 文档。

## 1. 在位资产

| 名称 | 路径 | 字节 | sha256 前 16 | 用途 | 可复用 |
|---|---|---|---|---|---|
| D2 冻结划分 | `lw_protocol_20261207/evidence/split_manifest.json` | 580,551 | `334c32042a0cb198` | 460 边 / 657 群体 / 82-33-43 分块 | ✅ 直接复用 |
| D2 边表 | `lcw_corpora_20261204/large/temporal/edges.npz` | 164,619,505 | `047cf2912515bc49` | 自然两步窗的表达与群体 | ✅ 直接复用 |
| D2 细胞清单 | 同上 `cell_manifest.tsv.gz` | 301,923 | `bd47ddc979836470` | 细胞→群体归属 | ✅ 直接复用 |
| D2 语料收据 | 同上 `receipt.json` | 6,472 | `1efc4cc1d044f1dc` | 来源/构建记录 | 只读参考 |
| D0 表达矩阵 | `lw_state_007/20261208/e04/data/expression.npy` | 4.65 GB | （只记字节/mtime） | 静态预训练语料 | ✅ 直接复用 |
| D0 基因轴 | `…/e04/data/axis.tsv` | 54,476 | `b8eb8a2153cf5d0c` | 2,048 Ensembl 固定轴 | ✅ 直接复用 |
| D0 元数据 | `…/e04/data/metadata.npz` | 663,353 | （只记字节/mtime） | 供体/样本角色 | ✅ 直接复用 |
| D0 清单 | `…/e04/data/manifest.json` | 1,814 | `48210c85fd3e2d82` | 语料构建参数 | 只读参考 |
| D0 主权重 | `…/e04/results/a2-full-s19/step-5000.pt` | 36,309,116 | `1ca1d5c9f5b3b595` | 继承编码器 | ✅ 直接复用 |
| D1 sci-Plex3 孔面 | `lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz` | 35,897,033 | （只记字节/mtime） | 同期响应对照 | ✅ 直接复用 |

大数组（`expression.npy`、`metadata.npz`、`sci-wells-2048.npz`）本轮只记字节与 mtime：完整读取的成本高于收据价值，且它们各自的构建收据与清单已在位。**若 v6 要拿它们做确认性结论，须在实验前补一次全量 sha256** 并写进该实验的协议。

## 2. 划分的内部结构（来自 manifest 原文）

| 字段 | 值 |
|---|---|
| schema / frozen | 1 / `true` |
| genes_sha256 / feature_order_sha256 | `93ca014b5d7ebf40…` / `5e1fa412b3cdeeea…` |
| normalization | human · log1p · `target_sum 1e4` · observation_unit=cell · source_kind=pretreatment · protocol=group |
| edges / populations | 460 / 657 |
| `independent_confirmation` | **`[]`（空）** |
| `historical_exposure` | `"Original formal test is historical development"` |
| exclusions | `[]` |
| 分块大小 | fit 82 · development 33 · historical_dev 43（合计 158） |
| fit 内的物理分量 | 81/82 同属一个分量（v5 `DECISIONS.md`、报告 L108） |

**结论：本轮准备没有改变"新独立确认单元 = 0"这一事实。** 端口变化、`autodl-tmp` 上多出的目录，都不构成新的物理分量。

## 3. 代码版本（v6 若要与 v5 比较，必须钉住这些）

| 文件 | sha256 |
|---|---|
| `natural/natural_gpu_rankfix.py` | `ca9ae9084845f99b10d886ef842fd665fd1fad0d71f27490876d573655842e3f` |
| `natural/natural_gpu.py` | `dec14aec3a32cbce76378cd1ba17e08d6f3c0d74f361d33c600aecbbb5f00bcd` |
| `natural/natural_reader.py` | `fd9c2aaae6fe5e12515880b36dd250b11780e0a98c9f08116b92efbf98aef4da` |
| `lw_protocol_20261207/code/probe.py` | `b8fe2ae2464247155d3615db34abb138632558d534367cc21f7e6da3ce2e206d` |
| `lw_state_002/code/matched_rollout.py` | `a6e7817ee0fce8cd1170c8d9c03fdc9da607d8778df740e7deccbf5324d7b1c9` |

四棵代码树的全量逐文件哈希在 `evidence/prep_env.json` → `code_trees`：
`lw_protocol_20261207/code` 13 文件（树哈希 `2cf30827…`）、`lw_state_002/code` 2 文件（`e1d3ce58…`）、
`lw_state_007/20261208/natural` **632 文件**（`262bd2c1…`，**含结果文件，不是纯代码树**）、`e04/code` 13 文件（`7f3662b5…`）。

⚠️ 远端 `/root/autodl-tmp` 顶层的仓库镜像（`README.md`、`idea.md`、`src/` 等，2026-12-07）**不受 git 管理**，无法证明对应哪个提交。v6 的代码部署一律从本目录 `code/remote/` 上传并记 sha256，不引用那份镜像。

## 4. 复用 / 重建的划分

| 资产 | v6 处理 | 理由 |
|---|---|---|
| D2 边表 + 划分 | **复用，不改** | 任何改动都会让与 v5 的比较失效；若要改必须显式写成新划分并重算全部对照 |
| D0 轴与权重 | **复用** | 轴哈希与 v5 记录一致；换轴等于换坐标，不可与旧数字并排 |
| D1 sci-Plex3 孔面 | **复用** | v5 用它做过同期响应臂；严格可交换训练单位为 0 的限制不变 |
| `e04/results/*` 其余 30 个目录 | 只读参考 | 多数是规模/容量对照，v6 若要引用必须先确认对应配置 |
| 外部 GEO 队列（GSE114412/175634/242524/154883/neolet …） | 只读参考 | v5 已判定它们全部**不提供新的独立供体确认单元** |

## 5. 明知为 0 的量（写在这里，防止后面被当成"还没找"）

| 计数 | 值 | 来源 |
|---|---|---|
| 新独立确认分量 | **0** | `split_manifest.json` `independent_confirmation: []` |
| 严格可交换的 D1 训练单位 | **0** | v5 `DATA_CONTRACT.md` |
| 核实的三时点独立供体窗 | **0** | v5 `DATA_AUDIT.md`（GSE334867/175634/242524/181743/167240 逐条否决） |
| 一个新中态 + 两个后续动作的真实配对 | **0** | v5 `DECISIONS.md`、报告 |
