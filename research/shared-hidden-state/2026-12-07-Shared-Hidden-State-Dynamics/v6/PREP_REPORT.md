# v6 基础准备报告（2026-12-08）

范围：把 v6 需要的**连接、环境、资产、口径**四件事落成可核验的事实，为任何后续实验提供起点。
**本轮不产生任何研究结果**：没有训练模型、没有改动数据、没有重算 v5 的任何指标。

---

## 1. 连接：新端点已建立，主机密钥与仓库 pin 一致

用户给的新端点为 `connect.westd.seetacloud.com:18853`（root）。仓库里既有的 `remote/westc_exec.py` 支持用 `CELL_SSH_HOST` / `CELL_SSH_PORT` / `CELL_SSH_USER` / `CELL_SSH_PASSWORD` 覆盖端点，因此**没有新增任何连接代码**，也没有把凭证写进树里。

实测：服务端主机密钥 `ssh-ed25519` sha256 = `7d79b1266d43faef3e9a477e71326f6a62c1af1710c87ec8a6f2bf951defe6df`，**与仓库自 2026-11-16 起对所有 westb/westc/westd 端点 pin 的值逐字节一致**，所以脚本的 pin 校验原样通过（不是新增的首次信任）。

这台机器**不是空机器**：`/root/autodl-tmp` 下 `lw_protocol_20261207`、`lw_state_002`–`lw_state_007`、`lcw_*` 全部在位，即 v5（LW-STATE-007）的运行现场就在这台主机上。仓库里 `westd` helper 记录的端口是 49725，现为 18853；主机与数据未变，只是端点端口变了。

## 2. 环境：解释器与 GPU 均可用，缺三个非阻塞的包

| 项 | 实测值 |
|---|---|
| 主机 / 内核 | `autodl-container-273hrqft4j-e8650475` / Linux 5.15.0-78，Ubuntu 22.04 |
| CPU / 内存 | 128 核 / **1007.5 GiB**（load 6.18 / 7.68 / 7.60，非独占） |
| GPU | RTX 4090，torch 报 **48,508 MiB**（nvidia-smi 报 49,140 MiB），驱动 580.105.08 |
| CUDA 真实分配 | ✅ `cuda True` + 一次 2048×2048 乘加成功；cuDNN 90100 |
| 解释器 | `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python` → `/root/miniconda3/bin/python`，Python **3.10.8** |
| 关键包 | torch **2.5.1+cu121**、numpy 1.26.4、scipy 1.14.1、anndata 0.10.9、h5py 3.12.1、pandas 2.2.3 |
| 缺包 | **sklearn / scanpy / ot 均缺失**（v5 的岭/核读出与 ED/MMD 都是自写实现，因此不阻塞；v6 若要用 OT 必须先说明） |
| 磁盘 | `/` 30 GiB（剩 25.9）；`/root/autodl-tmp` 650 GiB（**剩 253.2**） |
| PATH 陷阱 | **`python3` 不在 PATH**，裸调 `python3` 会 `command not found`；一律用上面的解释器绝对路径 |

## 3. 资产：v5 冻结的四类资产全部在位，哈希逐项一致

| 资产 | 路径（远端） | 字节 | sha256（前 16） | 与 v5 记录 |
|---|---|---|---|---|
| D2 自然划分 | `lw_protocol_20261207/evidence/split_manifest.json` | 580,551 | `334c32042a0cb198…` | ✅ 与 `natural_sha256` 完全相同 |
| D2 边表 | `lcw_corpora_20261204/large/temporal/edges.npz` | 164,619,505 | `047cf2912515bc49…` | ✅ 与 manifest 内 `checksums` 一致 |
| D2 细胞清单 | 同上目录 `cell_manifest.tsv.gz` | 301,923 | `bd47ddc979836470…` | ✅ 与 manifest 内 `checksums` 一致 |
| D0 基因轴 | `lw_state_007/20261208/e04/data/axis.tsv` | 54,476 | `b8eb8a2153cf5d0c…` | ✅ 与 v5 记录的轴哈希一致 |
| D0 主权重 | `…/e04/results/a2-full-s19/step-5000.pt` | 36,309,116 | `1ca1d5c9f5b3b595…` | ✅ 与 v5 记录的 checkpoint 哈希一致 |
| D0 表达矩阵 | `…/e04/data/expression.npy` | 4,653,949,056 | 仅记字节/mtime | 在位 |
| D1 sci-Plex3 孔面 | `lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz` | 35,897,033 | 仅记字节/mtime | 在位 |

划分内容包括：**460 条边、657 个群体**，`independent_confirmation` 为**空列表**，`historical_exposure = "Original formal test is historical development"`。归一化：human / log1p / `target_sum 1e4` / observation_unit=cell / source_kind=pretreatment / protocol=group。

v5 代码也在位并可哈希（v6 若要比较就必须固定版本）：
`natural_gpu_rankfix.py` `ca9ae908…`、`natural_gpu.py` `dec14aec…`、`natural_reader.py` `fd9c2aaa…`、`probe.py` `b8fe2ae2…`、`matched_rollout.py` `a6e7817e…`。
逐文件全量哈希在 `evidence/prep_env.json` 的 `code_trees`（632 / 13 / 13 / 2 个文件）。

## 4. 口径陷阱：5 条，第 1 条是本轮新发现

1. **【本轮新发现】`run.json` 的 `n_train` 不是实际训练窗数。** `natural_gpu_rankfix.py` 写出 `n_windows=len(rows)`、`n_train=int(fit.sum())`（第 247 行），而按 fraction 抽出的子集只在 `per_edge.jsonl` 里记为 `n_train=len(ix)`（第 229 行）。实测：`--fractions 0.25` 的一次运行，`run.json` 记 `n_windows 158 / n_train 82`，`per_edge.jsonl` 记 `n_train 22`。**若按 `run.json` 汇总"用了多少训练窗"，会把 22 读成 82。**
2. **158 ≠ 82。** 158 是严格窗口总数（fit 82 + development 33 + historical_dev 43），82 只是 fit。v5 报告里的"22/42/82 窗"指的都是 **fit 子集**。
3. **fit 的 82 窗里 81 窗同属一个物理分量**（v5 `DECISIONS.md`、报告 L108），因此留出后"同分量的反向隔离只有一个独立验证窗"——这是 E16 判 DATA_BLOCKED 的结构原因，不是样本量不足。
4. **跨预算不可比**：22/42/82 窗各有自己的共同参照 0.14113 / 0.13551 / 0.13083（v5 报告 L377），拿 22 窗的数与 82 窗的数并排是错的。
5. **跨坐标不可比**：E15 的方差在原生基因统计坐标下，不与 D2 的 log1p 误差混比（v5 报告 L140）；D1 孔均值与 D2 先编码每细胞再聚合属不同层级（L58）。

## 5. 冒烟：数据→GPU→评分整条链路 5 秒跑通

命令（远端，工作目录 `lw_state_007/20261208/natural`）：

```
natural_gpu_rankfix.py --out /root/autodl-tmp/lw_v6_20261208/prep/smoke_pca_s7 \
  --steps 20 --seeds 7 --fractions 0.25 --arms direct
```

| 观测量 | 值 |
|---|---|
| 划分 sha256（运行内自记） | `334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17` ✅ |
| 严格窗口 / fit / 训练分量 | 158 / 82 / **2** |
| 实际训练窗（per_edge） | **22** |
| 参数 / GPU 峰值 / 用时 | 16,317 / 18.8 MB / **4.99 s**（墙钟 6.4 s） |
| 训练损失 | 4.16156（step 1）→ 2.11725（step 20） |
| 逐边记录 | 152 行 = 2 个任务 × 76 个未见窗 |

结论：**代码、数据、GPU、评分器四者当前可用**，且运行的划分哈希与 v5 冻结值一致。这是本次冒烟的唯一用途；`--steps 20` 的损失值不构成任何科学结论，产物在 `prep/smoke_pca_s7/`，与结果目录分开。

## 6. 资源现状与风险

- 磁盘剩 **253 GiB**；v5 作业根占 **70 GiB**（e04 44 G、e05 13 G、natural 9.2 G）。若 v6 要下载新的独立队列（v5 已审计的候选里最大者 NeoLetExe 主矩阵 21.7 GB），现有余量够，但**任何 50 GiB 级下载前必须先出清理清单**。
- GPU 只有一张，且主机 load 6–8，说明**同容器外仍有其他负载**；v6 的所有计时必须按墙钟记录，不能当独占设备时间引用（沿用 v5 `RESOURCE_PLAN.json` 的口径）。
- `sklearn/scanpy/ot` 缺失：v6 若计划用它们，须先写进协议并单独验证安装，不要在实验中途装包。

## 7. 需要用户决定的一件事

`OBJECTIVE.md` 列了四个候选方向（均从 v5 自己的未决项推出，未做选择）。在目标确定之前，v6 不启动任何实验、不冻结协议——这是本轮的停止点。

## 8. 账面

- 新增目录 1（本目录），新增文件 11（7 份文档 + 1 个探针 + 3 份收据）。
- 远端新增：`/root/autodl-tmp/lw_v6_20261208/{code,evidence,prep,runs}`（`runs/` 空，留给正式实验），其中 `code/prep_probe.py` sha256 `d3dd1cdf…`、`evidence/prep_env.json` sha256 `796c253a…`、`prep/smoke_pca_s7/run.json` sha256 `b187b747…`。
- 已核验资产 10 项、代码树 4 棵、口径陷阱 5 条、冒烟 1 次。
- 未做：任何模型训练（除 20 步冒烟）、任何数据改动、任何 v5 指标重算、凭证落盘（0 次）。
