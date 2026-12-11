# 运行已拟合模型和重做实验

## 最小推理样例

在此研究目录运行，推理只需要 Python 和 NumPy。保留同一仓库相邻的 [上一轮模型](../../time-and-dynamics/2026-12-02-latent-time10/main/model.py)。加载的检查点是 Cuomo 的冻结研究模型，支持本研究验证过的两段 24 小时或直接 48 小时。输入 NPZ 含 `source[N,64]`（按样本、按这些特征中心化并除以总体标准差的群体表达）及按训练顺序排列的 `genes[64]`。

```bash
python forecast.py --input model/example.npz --route open --out two-steps.npz
python forecast.py --input model/example.npz --route direct --out direct.npz
python forecast.py --input model/example.npz --route same_direct --out same-direct.npz
```

输出为 `prediction`、从起点经过的小时数组 `elapsed_hours`、各起始阶段的 `origin_probability` 及基因顺序。开环的预测数组同时含 24 和 48 小时；两种直接调用只输出 48 小时。三个命令可分别与 [预期输出](model/expected.npz) 的对应键和 `probability` 比较。Windows 的最大绝对差为 4.45×10⁻¹⁶ 以下。

## 输入与固定版本

本次指定服务器目录为 `/root/autodl-tmp/lcw_horizon10_20261203`。上轮已发布的 [固定版本](https://github.com/1-Vast/LatentWorld/tree/70e097ab87b1c7b8e1a343de2e0c7af24f79a599) 同时提供原始 Cuomo 比较所用的模型与 StageClock。上一轮报告有[历史面板及其来源](../../time-and-dynamics/2026-12-02-latent-time10/REMOTE.md)。本轮服务器 `source/` 内的文件如下。

| 文件 | 生成方式或原始输入 |
|---|---|
| strober.npz | 将 GEO [GSE122380](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122380) 补充目录中的 `GSE122380_raw_counts.txt.gz` 保存为 `counts.txt.gz`（8,120,183 字节），执行 `python strober.py source/counts.txt.gz source/strober.npz`。输入 SHA-256 为 `acb9d551d47c045f99694588902eaae6e530abd4ec7e388aabc5fa7fc0385305`，含 16,319 个受测特征。按每列总量做 log1p(CPM)，只用已观察的 D0–D7；列标由细胞系与采样日共同决定。[全部取样列](strober-source.json) |
| tcell.npz、tcell4.npz | 按[获取和转换说明](data/DATA.md)生成 GSE140244、GSE197067 的完整四时点 NPZ。[准备程序](data/prepare_paired_tcells.py) |
| sleep.npz、rat.npz | 按[平台与样本筛选说明](external/DATA.md)分别构建 GSE56931 同人连续血样面板与 GSE250058 未给药动物对照；同一受试者或动物仅一条主轨迹。 |
| Cuomo | 沿用 `/root/autodl-tmp/lcw_three_tests_20261202a/development-panels.npz` 和同一归档的 `project/research/2026-12-02-staged-world/drug/development-input.npz`。原面板的 `omit` 行不属于训练、开发或外测。 |

所有输入产物的 SHA-256 见[原始面板核验记录](proof.json)。Strober 派生面板首次在本次固定，报告中先前指纹为空；NCBI 文件另做了 GZIP 完整性检查。T 细胞和连续采血数据在本地从公开处理文件准备，再上传服务器；Strober 计数在服务器直接下载、完成校验并转换。公开仓库保留脚本、权重、固定协议和评分。完整数组和分折权重保存在服务器 `runs/<研究>/<特征>/fold*/`。本地远程调用清单位于 `D:/cell/remote/lcw_horizon10_20261203`。

## 服务器重跑十轮及冻结外测

以下 Bash 使用这台服务器已有 CPU Python、NumPy 和 PyTorch。把 `code` 指向当前发布代码，结果写入新的 `out`。各研究分别做主面板开发，对四项新研究再做哈希面板。每折只用训练样本拟合参数，用开发群体的真实终点接受或拒绝。随后第二趟命令读取冻结选择并写出留出推理。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=/root/autodl-tmp/lcw_horizon10_20261203
code="$run"
core=/root/autodl-tmp/lcw_latent_time10_20261202/release-source
previous="$core/research/2026-12-02-latent-time10/main"
archive=/root/autodl-tmp/lcw_three_tests_20261202a
cuomo="$archive/development-panels.npz"
raw="$archive/project/research/2026-12-02-staged-world/drug/development-input.npz"
out="$run/reproduction/runs"
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export PYTHONPATH="$core:/root/autodl-tmp/lcw_time_core_ba8d2e46/test-deps:/root/autodl-tmp/lcw_server_rollout_20261201/deps:$archive/deps"
for op in develop evaluate; do
  for name in cuomo strober tcell sleep rat; do
    file="$run/source/$name.npz"
    features="temporal hash"
    if [ "$name" = cuomo ]; then file="$cuomo"; features=temporal; fi
    for feat in $features; do
      "$py" -B "$code/study.py" "$op" --study "$name" --features "$feat" --panel "$file" --core "$core" --previous "$previous" --out "$out/$name/$feat"
    done
  done
done
for fold in "$out"/*/*/fold*; do
  "$py" -B "$code/verify.py" --run "$fold" --out "$fold/verification.json"
done
"$py" -B "$code/aggregation.py" --runs "$out" --out "$run/reproduction/scores.json"
"$py" -B "$code/gap.py" --runs "$out" --out "$run/reproduction/gap.json"
for probe in audit_panel rank_probe readout_probe; do
  "$py" -B "$code/$probe.py" --runs "$out" --source "$run/source" --cuomo "$cuomo" --previous "$previous" --out "$run/reproduction/$probe.json"
done
for op in develop score; do
  "$py" -B "$code/direct_challenge.py" "$op" --runs "$out" --source "$run/source" --cuomo "$cuomo" --previous "$previous" --out "$run/reproduction/dedicated-$op.json"
done
```

独立的外域增量训练按照[辅助研究协议](auxiliary/PROTOCOL.md)执行。在同一环境继续运行以下命令重建开发和留出选择。

```bash
for op in develop score; do
  "$py" -B "$code/auxiliary/transfer.py" "$op" --previous "$previous" --panel "$cuomo" --feature-panel "$raw" --aux "$run/source/tcell.npz" "$run/source/tcell4.npz" --out "$run/reproduction/auxrun"
done
"$py" -B "$code/auxiliary/verify.py" --previous "$previous" --feature-panel "$raw" --out "$run/reproduction/auxrun"
```

[开发记录](development.json) 给出全部 25 个折/特征配置的角色、选择和逐轮决策。[冻结指纹列表](development.sha256) 对应服务器逐折的原始 `frozen.json` 字节。主研究训练及诊断采用完全确定的全批次计算，报告中的不确定性评估以独立生物群体配对重采样得到。
