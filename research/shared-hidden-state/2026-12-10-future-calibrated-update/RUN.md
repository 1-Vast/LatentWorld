# 在授权服务器复跑未来校准更新

2026-12-11 已在新授权服务器重建，上游根目录及父权重路径沿用下方约定。该次重算的主输出位于 `/root/autodl-tmp/lcw_future_calibrated_update_20261210`，其下 `main/` 为模型与逐窗预测，`change/` 为变化归因，`momentum_with_nodes/` 为覆盖全部 Blake 合法切点的速度试验，`batch/` 为两个重复供体的实测对照。新机的正式边与 Tabula 父权重均通过原输入指纹核对。核验范围及容差见[历史与新机摘要比较](replay_comparison.json)。

以下 Bash 命令按顺序在同一个远程 shell 中执行。历史实验包根目录是 `/root/autodl-tmp/lcw_future_calibrated_update_20261210`。以下默认值来自该次运行或父包记录。迁移到另一台已授权机器时，可通过环境变量指定实际挂载或源码位置。新输出统一写入服务器上新建的目录。父包的冻结产物、2,048 基因输入以及 HUES8 原始计数复核分别见[父包运行说明](../2026-12-10-rna-pretrain-dynamics/RUN.md)和[HUES8 计数核验](../../time-and-dynamics/2026-12-10-stage1b-improve/external/hues8_verify.json)。

## 环境与冻结输入

```bash
set -euo pipefail
D=${LCW_DATA_ROOT:-/root/autodl-tmp}
SRC=${UPDATE_SRC:-$D/lcw_future_calibrated_update_20261210}
R=${RNA_PREVIOUS:-$D/lcw_rna_pretrain_dynamics_20261210}
C=${STAGE1B:-$D/lcw_stage1b_twenty_20261210}
CORPUS=${LCW_CORPUS:-$D/lcw_corpora_20261204}
PY=${LCW_PYTHON:-/root/miniconda3/bin/python}
PARENT=${TABULA_PARENT:-$D/lcw_state_law.6orkOt2q/tabula-parent.pt}
A="$R/pretrained/edges.npz"
CAP="$R/capacity"
PANEL="$R/panel_control"
HUES8=${HUES8_ARCHIVE:-$C/external/hues8_edges.npz}
FORMAL=${FORMAL_EDGES:-$CORPUS/large/temporal/edges.npz}
CATALOG=${GENE_CATALOG:-$CORPUS/catalog/genes.tsv}
export PYTHONPATH="$R/panel_code:$R:$C/native:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$SRC"
WORK=$(mktemp -d "$D/lcw_future_update_replay.XXXXXXXX")
FUTURE="$WORK/future"
RAW="$WORK/blake_raw"
BLAKE="$WORK/blake"
EXT="$WORK/external"
SUP="$WORK/supplement"
OFFSET="$WORK/offset"
CHANGE="$WORK/lag_change"
printf 'Run directory: %s\n' "$WORK"

"$PY" -B -c 'import numpy, pandas, torch, capacity, rna_flow, observe; from src.world.training import load_world'
```

`$A` 是前轮从预训练编码器得到的边档案，供主实验和源侧拟合使用。`$FORMAL` 保存原始细胞袋，外源脚本用它从头编码 Cuomo 对照。独立核验器绑定原始边、capacity 权重和完整预测的 SHA256，复跑时优先使用已归档的相同文件。`UPDATE_SRC` 应指向直接含本包 Python 脚本的目录。[输入指纹与覆盖](update_verification.json)

## 主实验、独立复算及可达范围

```bash
"$PY" -B future_update.py --edges "$A" --capacity "$CAP" \
  --panel-control "$PANEL" --out "$FUTURE"
"$PY" -B verify_update.py --edges "$A" --capacity "$CAP" \
  --panel-control "$PANEL" --out "$FUTURE"
"$PY" -B reachable.py --run "$FUTURE" --out "$WORK/reachable"
```

主程序输出 `queries.npz` 和两种面板 × 两种训练跨度 × 两种基因方向的八套权重与完整预测。对照记录包括 329 个查询、66 个在两个时距复用的切点。`update_verification.json` 核对物理时间、允许的训练目标、拟合驻点与评分。`reachable/oracle_states.npz` 和 `reachable/reachable_summary.json` 使用测试真值诊断冻结读出的误差下界，单列于可部署模型之外。[主实验协议](PROTOCOL.md) · [可达范围回执](reachable_summary.json)

## 从作者计数与 GEO 样本记录准备 Blake

下载在服务器执行。公开计数表保持 gzip 压缩原样。SOFT 取该系列全部 GSM 的文本导出，保持原始换行。该请求返回 258,600 字节，SHA256 与归档输入一致。两项校验均可在编码前进行。[计数下载目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE98nnn/GSE98411/suppl/) · [GEO 样本导出](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98411&targ=gsm&form=text&view=full) · [Blake 输入回执](blake_audit.json)

```bash
mkdir -p "$RAW"
curl --fail --location --retry 3 \
  'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE98nnn/GSE98411/suppl/GSE98411_RNA_counts.txt.gz' \
  --output "$RAW/counts.txt.gz"
curl --fail --location --retry 3 \
  'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98411&targ=gsm&form=text&view=full' \
  --output "$RAW/samples.soft"
(
  cd "$RAW"
  sha256sum -c - <<'DIGESTS'
a974407df7d54cdbee9453dc46f682810e7b6011b1797579afc1b814fe61c347  counts.txt.gz
840ca00c72479e15eee40e802415a6e57b3b1687edeea1292365ab19dc7cbca8  samples.soft
DIGESTS
)
"$PY" -B blake.py --data "$RAW" --previous "$R" --parent "$PARENT" \
  --out "$BLAKE" --device cuda
NODES="$BLAKE/nodes.npz"
```

`blake.py` 读取 32 条人源样本记录，按作者标注排除 H1B_D0，留下 6 位供体在两个实验批次形成的 8 条供体–批次轨迹，共 31 个群体样本。对每个库，以作者表中全部 30,030 行的总计数归一到一万，再在正式基因轴上取 log1p，与 1,891 个已观测基因掩码一起送入冻结的 Tabula 编码器。输出为 `nodes.npz` 与 `blake_audit.json`。每个样本按一个 bulk 表达向量编码。[准备程序](blake.py)

## 外源、替补面板、基线偏移与变化量

```bash
"$PY" -B external.py --hues8 "$HUES8" --formal "$FORMAL" \
  --parent "$PARENT" --capacity "$CAP" --panel-control "$PANEL" \
  --future "$FUTURE" --nodes "$NODES" --out "$EXT" --device cuda

"$PY" -B supplement.py --nodes "$NODES" --edges "$A" --capacity "$CAP" \
  --panel-control "$PANEL" --catalog "$CATALOG" --future "$FUTURE" --out "$SUP"

"$PY" -B baseline_innovation.py --edges "$A" --capacity "$CAP" \
  --future "$FUTURE" --external "$EXT" --out "$OFFSET"

"$PY" -B lag_change.py --edges "$A" --capacity "$CAP" \
  --future "$FUTURE" --external "$EXT" --offset "$OFFSET" --out "$CHANGE"
```

| 阶段 | 可核对的服务器产物与覆盖 |
|---|---|
| 外源 | `external/summary.json`、`external/verification.json` 及来源目录内的逐窗预测。历史回执包含 HUES8、Blake、未掩码 Cuomo 重放和外部轴掩码敏感性。完整链需要同时传入 HUES8 和 Blake。[外源协议](EXTERNAL.md) |
| 替补面板 | `supplement/source_fit/` 保存源侧重拟合权重。`old7`、`adapted8`、`adapted8_drop_new` 各有完整结果。`supplement/summary.json` 中的 `verified` 核对三者计分轴、开环结果和实际观测数。[替补面板回执](supplement_summary.json) |
| 基线偏移 | `offset/summary.json`、`offset/source/` 与各来源各方向的预测和行索引。此步骤读取外源归档，源训练采用起点和切点的同面板残差差分。[偏移检验](OFFSET.md) |
| 实测变化量 | `lag_change/source_scales.npz`、逐来源逐方向 `changes.npz`、`summary.json`、`verification.json`。沿用同一批外部起终点和已归档更新，检验相对于实测起点的 RNA 变化。[变化量目标](CHANGE.md) |

完整权重、预测矩阵、原始数据和逐窗档案均留在服务器。研究目录中按阶段加前缀的 JSON 是便于核对的历史摘要。

## 新机重建与历史小摘要比对

完成上述外推与变化归因后，使用以下命令复跑速度试验及跨批供体差。完整 Blake 节点可补得 H1B_D2 的实测切点；该向量只用于评估切点后的实际变化。

```bash
"$PY" -B momentum.py --edges "$A" --future "$FUTURE" --external "$EXT" \
  --nodes "$NODES" --out "$WORK/momentum_with_nodes"
"$PY" -B verify_momentum.py --run "$WORK/momentum_with_nodes" --future "$FUTURE" \
  --edges "$A" --nodes "$NODES"
"$PY" -B batch_contrast.py --nodes "$NODES" --change "$CHANGE" --out "$WORK/batch"
```

默认的独立核验绑定历史边、capacity 权重与预测三个 SHA256。仅对已登记的新 GPU 重建档案，在同一命令显式加 `--rebuilt-profile`。程序仍检查三项固定指纹、源登记、许可行与基因、拟合驻点、两时距逐行状态、完整 RNA 和计分。新机回执增加 `input_profile` 标识。[独立核验器](verify_update.py)

```bash
"$PY" -B verify_update.py --rebuilt-profile --edges "$A" --capacity "$CAP" \
  --panel-control "$PANEL" --out "$FUTURE"
```

完成六个阶段后，用 `replay_metrics.py` 比较其 JSON 摘要。`HISTORY_SUMMARY` 指向存有本包六份历史小摘要的目录。`REBUILT_RUN` 指向本次新机结果根目录。程序可读取上文的 `future/`、`lag_change/` 布局，也可读取新重放的 `main/`、`change/` 布局；其余阶段为 `reachable/`、`external/`、`supplement/`、`offset/`。示例假定本次六个结果与 `history_summary/` 都在 `$WORK` 下，可以按实际位置覆盖这两个变量。

```bash
HISTORY_SUMMARY=${HISTORY_SUMMARY:-$WORK/history_summary}
REBUILT_RUN=${REBUILT_RUN:-$WORK}
"$PY" -B replay_metrics.py --historical "$HISTORY_SUMMARY" --rebuilt "$REBUILT_RUN" \
  --out "$REBUILT_RUN/replay_comparison.json"
```

比较器对方法、培养和供体身份、样本数、时间表与基因覆盖逐项核对。浮点容差默认为 $10^{-6}+10^{-5}\max(|x_{\rm old}|,|x_{\rm new}|)$，回执始终记录每阶段实际最大绝对差、相应位置和两个原值。主比较另存两个基因方向的 RMSE 差、主要模型的绝对 RMSE 及变化方向的余弦，列出各方向和两方向等权均值的胜负翻转。结构、超容差或主结论翻转时仍写出回执，并返回非零状态。文件指纹的差异独立列示。此比较的证据限于摘要统计；行级预测与增益重放见各自的 `update_verification.json`。

