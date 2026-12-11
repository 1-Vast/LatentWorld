# E17 预注册协议 · 修正能量/对齐分解与两条上界

**冻结时间**：2026-12-08（先于任何计算写下；下方判据在跑之前定，跑完只填"结果/判读"，不改判据）
**性质**：纯再分析。不训练模型、不改数据、不新增划分。
**执行**：`v6/code/remote/e17_decompose.py`，远端 `no_llm` 序列执行，产物 `evidence/e17_report.json` + `evidence/e17_per_window.jsonl`。

## 1. 数据

| 文件 | 字节 | sha256 |
|---|---|---|
| `natural/inherit/per_edge.jsonl` | 7,976,411 | 运行时记录（见 `e17_report.json` → `assets`） |
| `natural/inherit/predictions.npz` | 1,015,043,909 | 运行时记录 |
| `natural/pca_rankfix/per_edge.jsonl` | 7,982,539 | 运行时记录 |
| `natural/pca_rankfix/predictions.npz` | 1,013,550,675 | 运行时记录 |

结构已实测：`inherit` 与 `pca_rankfix` 各 **9,576** 条逐边记录 = 3 seeds (7/17/29) × 3 fractions (0.25/0.5/1.0) × 7 arms × 2 tasks × **76 个留出窗**；
`predictions.npz` 各 **976** 个键 = 18 个 (seed,fraction,task) 前缀 × 54 个名字 + 4 个全局数组（`edge` / `measured` / `displacement` / `observe`），每键 (158, 2,048)。

**窗口角色**：全部为留出窗（`development` 33 + `historical_dev` 43）。**本轮不触碰任何确认集**（确认集本为空）。

## 2. 度量语义（照抄实现，不重新定义）

```
mean_losses(pred, target, mask) = Σ_g mask·(pred−target)² / Σ_g mask          # probe.py:33
common = common_by_context(schedule, fit, label, groups, probe.weights)       # 每 schedule 的训练侧加权均值
energy   E_i = mean_losses(pred_i − common_i, 0, mask_i)
alignment A_i = ⟨pred_i − common_i, y_i − common_i⟩_mask,i  （= 归档的 *_alignment）
excess   Δ_i = err_i − err_common,i = E_i − 2A_i                              （恒等式）
```

**已知的循环性**：归档字段 `*_alignment = (err_common + energy − err)/2` 是**由恒等式反解**的（`natural_gpu_rankfix.py:232`），因此"检验该式成立"没有信息量。本轮把 `A`、`E` **从 `predictions.npz` 独立重算**一次（S1），之后只用分解的**推论**（S2–S5）。

聚合权重：`w = 1/(同 (culture,trajectory) 对的出现次数 × 该 culture 的轨迹数)`，与 `probe.weights` 一致，在 76 个留出窗上计算。**单位 = 窗口**；不把同轨迹的多条边当独立重复。

## 3. 预注册检验与判据

| 编号 | 检验 | 判据（先写死） |
|---|---|---|
| **S1** 口径核对 | 对 `seed=7, fraction=1.0, task=absolute` 的全部臂/名字，用 `predictions.npz` 重算 E、A，与归档值比 | 相对偏差 ≤ 1e-6 → **口径一致**，可继续；否则停止判读 |
| **S2** 幅度 vs 方向 | 每个 (run, arm, name, task, fraction) 的 ρ = A/E 分布（加权中位数） | 中位 ρ ≤ 0.25 → **能量主导**（修正被系统性高估）；0.25–1 → 混合；≥1 → 对齐主导（只需放大） |
| **S3** 单参数上界 | 逐窗最优标量 s*=A/E 下的风险 `Δ* = −A²/E`，加权求和后与加权 `mean(err_common)` 比 | 相对增益 g3 < 1% → **任何幅度修正都救不了**；1–10% → 空间有限；≥10% → 幅度是实质问题 |
| **S4** 臂选择上界 | 同一 (seed,fraction,task,window) 上取所有 (arm,name) 的最小误差（事后），与 `err_common` 比 | 相对增益 g4 < 1% → **连事后选臂都没用，不是选择问题**；≥1% → 存在选择空间 |
| **S5** 可发现性 | 以 E 为分数、以"修正是否有用"（`err < err_common`）为标签，算 AUC；另算 Spearman(E, A) | AUC ∈ [0.45, 0.55] → **能量无法指示修正是否有用**（信息上不可发现）；否则存在可发现信号 |

补充（描述性，无判据）：`err < err_common` 的比例、A ≤ 0 的比例、各预算（0.25/0.5/1.0）分档。

## 4. 判读规则

- S2、S3、S4、S5 四个判据**联合**给结论，不做单项裁剪；出现矛盾（例如 S3 小但 S4 大）时，两条上界都要报，并说明它们分别对应"幅度"与"选择"两种可能的补救。
- 22/42/82 三档**分档报告，互不比较**（各档有自己的参照）。
- 若 S1 失败：不解释、不裁剪，先在本文件追加"口径偏差记录"再重跑。
- 任何"恰好 1.000 / 恰好 0"的整数值先当作代码错（v5 的 `indptr` 陷阱），不得直接采信。

## 5. 曝光与预算

- 曝光：仅复用已曝光的留出窗；**无新数据、无新确认**。
- 预算：单次 CPU 分析，墙钟上限 30 分钟、内存上限 64 GiB；超限即停并回报。
- 产物大小：`e17_report.json` < 1 MB；`e17_per_window.jsonl` < 20 MB。
