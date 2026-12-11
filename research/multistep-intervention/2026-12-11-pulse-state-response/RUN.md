# 光脉冲共享状态实验的远程复现

在授权 Linux 服务器上执行下列 Bash 命令。先进入已上传的本包源码目录，保留各 Python 文件的相对位置。数据准备需要 NumPy、pandas、requests 和 PyYAML，拟合与独立复算使用 NumPy。本轮实际归档根为 `/root/autodl-tmp/lcw_pulse_state_response_20261211`。从空目录复现时可先设置 `PULSE_RUN` 指向新的远程目录，以保留原档。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE="$PWD"
RUN="${PULSE_RUN:-/root/autodl-tmp/lcw_pulse_state_response_20261211}"
LEGACY="${PULSE_LEGACY:-/root/autodl-tmp/lcw_state_reuse_20261202/pulses}"
mkdir -p "$RUN"
python -B -c 'import numpy, pandas, requests, yaml; print(numpy.__version__, pandas.__version__, requests.__version__, yaml.__version__)'
test -f "$CODE/pulse_flow.py"
```

## 二值日程与源权重

`LEGACY` 应含同一历史发布的 `panel.npz`、`complement-panel.npz`、`run.py`、`development.json`。若新机尚未恢复这四件文件，可用下面的条件分支重新生成。变量 `LEGACY_CODE` 应指向历史包中实际上传的 `prepare.py` 和 `run.py` 所在目录；远程保留项目原目录结构时使用下列默认值。重建另写 `$RUN/legacy`，开发阶段生成的 `development.json` 绑定同次生成的面板 SHA-256。[历史输入与代码](../../midpoint-state/2026-12-02-state-reuse/pulses/REPORT.md)

```bash
if [[ ! -f "$LEGACY/panel.npz" || ! -f "$LEGACY/complement-panel.npz" ||
      ! -f "$LEGACY/development.json" || ! -f "$LEGACY/run.py" ]]; then
  LEGACY_CODE="${LEGACY_CODE:-$CODE/../../midpoint-state/2026-12-02-state-reuse/pulses}"
  LEGACY="$RUN/legacy"
  mkdir -p "$LEGACY"
  cp "$LEGACY_CODE/run.py" "$LEGACY/run.py"
  python -B "$LEGACY_CODE/prepare.py" --position 1 --out "$LEGACY"
  python -B "$LEGACY_CODE/prepare.py" --position 2 --out "$LEGACY"
  python -B "$LEGACY/run.py" develop
fi
python -B "$CODE/pulse_flow.py" --legacy "$LEGACY" --out "$RUN/binary"
python -B "$CODE/verify_pulse.py" --binary "$RUN/binary"
WEIGHTS="$RUN/binary/weights.npz"
```

源侧在 MCF10A 二值日程重复 1、2 上拟合，重复 3 选参，随后用 1–3 冻结参数；重复 4、5 的两个视野用于评分。输出包括 `weights.npz`、`heldout.npz`、`branches.npz`、`summary.json` 和 `verification.json`。已归档的复算回执含 3,072 行、32 个窗口、4 个配对分支。可对照程序输出中的 `verified` 与权重指纹。独立程序从冻结权重与归档数组重放预测及指标，来源拟合由上一步完成。[协议](PROTOCOL.md) · [二值日程回执](binary_verification.json)

## 四份不规则日程与八个 BEAS-2B 技术孔

```bash
python -B "$CODE/prepare_irregular.py" --out "$RUN/irregular"
python -B "$CODE/prepare_beas.py" --out "$RUN/beas" --replicate 1
python -B "$CODE/prepare_beas.py" --out "$RUN/beas" --replicate 2
```

MCF10A 生成 `min{10,20}_optmean_rep{1,2}.npz` 四份。BEAS-2B 四个日期各有两个无抑制剂技术孔。第一孔写 `beas/YYYY-MM-DD.npz`，第二孔写 `beas/rep2/YYYY-MM-DD.npz`。同日两孔文件名相同，内容与轨迹身份分别对应各自原始孔。两次准备按上面顺序运行，共用 `beas/raw/` 中的作者 YAML，各孔下载自己的跟踪成员并验证 CRC32。每份面板提供按分钟排列的 `time`、`light`、按轨迹排列的 `track` 和形状为轨迹数乘分钟数的 `y`。下游默认评分使用 `y`，即当帧核内/全图强度的自然对数。背景校正量另外保存在 BEAS 面板中。[源文件、波长、日期和日程](SOURCES.md)

## 冻结迁移、动作曲线和观测更新

按队列分别运行下面三个批次。脚本以输入文件的 stem 作为场标识。同一天两个孔必须分别调用迁移、观测更新和核验程序，并分别写入独立目录；把两组同名日期一起传入会产生标识冲突。显式指定四个日期也能避免误收原始缓存或其他 NPZ。独立核验使用与对应批次逐项相同的输入。

```bash
run_fields() {
  local cohort="$1"
  shift
  python -B "$CODE/transfer.py" --weights "$WEIGHTS" --fields "$@" --out "$RUN/transfer_$cohort"
  python -B "$CODE/verify_pulse.py" --binary "$RUN/binary" --external "$RUN/transfer_$cohort" --fields "$@"
  python -B "$CODE/shape.py" --weights "$WEIGHTS" --transfers "$RUN/transfer_$cohort" --out "$RUN/shape_$cohort"
  python -B "$CODE/verify_shape.py" --weights "$WEIGHTS" --transfers "$RUN/transfer_$cohort" --shape "$RUN/shape_$cohort"
  python -B "$CODE/susceptibility.py" --legacy "$LEGACY" --weights "$WEIGHTS" --fields "$@" --out "$RUN/memory_$cohort"
  python -B "$CODE/verify_susceptibility.py" --run "$RUN/memory_$cohort" --legacy "$LEGACY" --weights "$WEIGHTS" --fields "$@"
}
dates=(2024-10-22 2024-11-27 2024-12-23 2025-02-04)
irregular=("$RUN"/irregular/min{10,20}_optmean_rep{1,2}.npz)
well1=()
well2=()
for day in "${dates[@]}"; do
  well1+=("$RUN/beas/$day.npz")
  well2+=("$RUN/beas/rep2/$day.npz")
done
run_fields irregular "${irregular[@]}"
run_fields beas1 "${well1[@]}"
run_fields beas2 "${well2[@]}"
```

每个迁移目录有逐场 `*_open.npz`、`*_branches.npz` 及评分、核验 JSON。每个观测更新目录有 `gain.npz`、逐场完整预测、评分与核验。三次调用 `susceptibility.py` 都仅用相同源面板的重复 1–3 估计同一个标量增益，也会重复输出相同的二值留出评分。报告时这些二值数据只计一次。形状分析用同队列其他场的实测响应构造诊断模板；独立运行将模板限定在相应研究与孔次。输出 `shape_vectors.npz` 和 `summary.json`。[迁移与事后形状诊断](TRANSFER.md) · [个人响应记忆的估计与对照](MEMORY.md)

初步迁移评分曾允许同一轨迹上一个臂的起点读数落入另一臂的目标窗口，例如 min10 重复 1 的第 969 与 980 分钟。最终比较使用当前 `transfer.py` 重新生成各组迁移结果，然后重新运行 `shape.py`。修正保留原候选编号，要求两臂起点至少相距 21 分钟；`verify_pulse.py` 独立核验每臂的 [−11,−1] 分钟与对臂的 [0,+9] 分钟无交集。`transfer_*/summary.json` 的各场 `branch.cross_target_excluded` 记录实际剔除数。`initial_transfer.json` 仅用于追溯初步探索。

BEAS-2B 先按本实验协议在孔内汇总，再在同一日期内等权平均两个技术孔，最后等权汇总四个采集日。四日使用同一份 59 脉冲日程。MCF10A 不规则实验则有四个日期、四条不同的实测日程。按日或孔摘要报告实际可评分窗口、轨迹覆盖和缺失；同一个细胞的重叠时窗共用读数。

## 按采集日汇总

```bash
python -B "$CODE/aggregate_dates.py" --root "$RUN" --out "$RUN/date_summary.json"
```

入口仅读取三个队列的九份 `summary.json`，逐组核对源权重与测试面板指纹。输出分别保留 MCF10A 和 BEAS-2B 的 `dates` 及 `date_macro`。每个日期、每一层列出参与评分的孔。对组内中心化 R²，先在原孔上用该孔的中心化均方误差与空模型均方误差求 R²，再在日内和日期间分别作等权算术平均。可评 R² 的孔和日期另列；空模型分母为零或相应层无可测窗口时保留空值。全 120 分钟结果使用 `local_matched_fixed` 的整体曲线 RMSE，固定基线分支使用 `pair_curve_rmse` 和观测曲线第 +2、+6 分钟。RMSE 也做孔内已发布分数的日期宏平均。划分轨迹两半的形状指标基于 +1 至 +9 分钟。覆盖计数累计孔内窗口、细胞窗或脉冲对，可能重复使用同一细胞及事件。

## 回传小汇总

单脉冲记忆的时间顺序消融沿用每臂同一个细胞的完整既往响应，逐场复算原序并保存均匀、逆序权重的预测。BEAS-2B 的两种荧光归一化共用一个有效轨迹掩码，程序对已保存的事实分支做读出敏感性分析。

```bash
for cohort in irregular beas1 beas2; do
  python -B "$CODE/order_memory.py" --root "$RUN" --group "$cohort" --out "$RUN/order_$cohort"
done
python -B "$CODE/readout_sensitivity.py" --root "$RUN" --out "$RUN/beas_readout_sensitivity.json"
```

以下命令在服务器上只打包列出的 JSON。完整 CSV/YAML、NPZ 轨迹、模型权重、逐细胞预测和分支曲线保存在各自远程目录。

```bash
receipts=(date_summary.json beas_readout_sensitivity.json binary/summary.json binary/verification.json irregular/source.json
          beas/summary.json beas/rep2/summary.json)
for cohort in irregular beas1 beas2; do
  receipts+=("transfer_$cohort/summary.json" "transfer_$cohort/verification.json"
             "shape_$cohort/summary.json" "shape_$cohort/verification.json" "memory_$cohort/summary.json"
             "memory_$cohort/verification.json" "order_$cohort/summary.json")
done
tar -C "$RUN" -czf "$RUN/pulse-summaries.tar.gz" "${receipts[@]}"
tar -tzf "$RUN/pulse-summaries.tar.gz"
```

在本机从本包目录取回汇总。若自定了 `PULSE_RUN`，把远程路径换成本次输出根。

```powershell
scp -P 30020 root@connect.westd.seetacloud.com:/root/autodl-tmp/lcw_pulse_state_response_20261211/pulse-summaries.tar.gz .
```
