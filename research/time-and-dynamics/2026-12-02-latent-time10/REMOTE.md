# 从固定输入重做十轮实验

本次研究保存在服务器 `/root/autodl-tmp/lcw_latent_time10_20261202`。Cuomo 和 WOT 使用先前保存在同一服务器的固定面板。人体血液实验从作者的 RData 在本地转换，服务器负责训练和推理，然后将逐人、逐查询的预测传回本地，从原始 RData 独立验分。

## 一、输入与运行环境

| 数据或依赖 | 服务器上的既有路径 | 用途 |
| --- | --- | --- |
| Cuomo 原始群体 RNA 与有序基因名称 | `/root/autodl-tmp/lcw_three_tests_20261202a/project/research/2026-12-02-staged-world/drug/development-input.npz` | `cu_mean` 含 94 条历史、4 个阶段、64 个基因。标识字段为 `genes`。复核从本文件重建训练、开发和外测行 |
| Cuomo 实验划分和建模矩阵 | `/root/autodl-tmp/lcw_three_tests_20261202a/development-panels.npz` | 训练、开发和外测分别含 8、3、3 个培养实验 |
| LatentWorld v4 发布代码 | `/root/autodl-tmp/lcw_v4_integration_20261202/release` | 提供 Cuomo 主实验调用的 `src.world.physical_time.StageClock` |
| WOT RNA 群体均值 | `/root/autodl-tmp/lcw_three_tests_20261202a/wot.npz` | GSE115943 的固定 128 基因面板。原研究按采样日、培养条件和测量批次提供群体快照。[原研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402800/) · [面板提取记录](../2026-12-02-time-model/wot_source.json) |
| 全血两份转换面板 | 本次服务器目录下的 `source/circadian-panel.npz`、`source/confirmation-panel.npz` | 第一份含建模研究和第一外测研究，第二份额外含独立确认研究 |

在服务器 Bash 设置路径。以下命令将新结果写进新目录，保留首次运行的 `main-run`、`wot-run`、`circadian-run` 和 `blood-confirm`。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
study=/root/autodl-tmp/lcw_latent_time10_20261202
archive=/root/autodl-tmp/lcw_three_tests_20261202a
core=/root/autodl-tmp/lcw_v4_integration_20261202/release
panel="$archive/development-panels.npz"
cuomo="$archive/project/research/2026-12-02-staged-world/drug/development-input.npz"
wot="$archive/wot.npz"
inputs="$study/source"
work=$(mktemp -d "$study/replay.XXXXXX")
cd "$work"
```

## 二、Cuomo 隐阶段与两段转移

下列命令拟合十轮开环和十轮同信息直达对照，再从原始表达及分组重建评分。每条历史生成 D0→D2 和 D1→D3 两个隐藏起始日的查询，两段各 24 小时。统计时先在培养实验内平均，再给每个实验等权。解码实测终态和实测中态重启均使用了额外观察，分别作为诊断列保存。[预设协议](main/PROTOCOL.md)

```bash
"$py" -B "$study/main/study.py" --core "$core" --panel "$panel" --feature-panel "$cuomo" --gene-key genes --out main-run
"$py" -B "$study/verify_main.py" --source "$cuomo" --panel "$panel" --run main-run --out main-verification.json
"$py" -B "$study/main/phase_controls.py" --core "$core" --panel "$panel" --run main-run --out main-run
"$py" -B "$study/main/time_flow.py" --core "$core" --panel "$panel" --run main-run --out main-run
"$py" -B "$study/composition.py" --run main-run --out composition.json
"$py" -B "$study/main/model.py" --weights main-run/weights.npz --input main-run/example.npz --out replay.npz
```

`development.npz` 保存每一开发候选的预测，`frozen.json` 保存选择记录，`test.npz` 保存外测预测及诊断。部署示例只提供有序 `genes` 和 `source`。重放输出为 `prediction`、`origin_probability` 及 `genes`。同模型的两次 24 小时转移与一次 48 小时直达可由 `composition.json` 按培养实验比较。

## 三、WOT 培养条件与时间外推

先确认输入 SHA-256，再运行冻结的 C1 开发和 C2 评价。追加两项对照分别检验训练历史中邻近起点的经验变化，以及固定模型按不同方式推进时间的结果。各相邻查询共享的生物材料及时间点见划分协议。[WOT 协议](external/PROTOCOL.md)

```bash
echo "45fee8343a78d97d1d2b21c128d993bf5fcd7e01cb2db01e0b24657e26903e56  $wot" | sha256sum -c -
"$py" -B "$study/external/wot.py" --panel "$wot" --out wot-run
"$py" -B "$study/external/verify.py" --panel "$wot" --run wot-run --out wot-run/verification.json
"$py" -B "$study/external/analog.py" --panel "$wot" --run wot-run
"$py" -B "$study/external/fixed_flow.py" --panel "$wot" --run wot-run
```

## 四、人体血液周期的原始数据及本地转换

作者 TimeMachine 仓库提交 `122d095d147557e20842cca55eb454d42b589375` 的 `data/TMexampleData.Rdata` 同时包含 `all.expr`、`all.meta`。固定原文件为 58,564,734 字节，SHA-256 为 `1484dbaf0724b9e8df499385a87200d4bd93f13cb6c3b967e32a80f08d113676`。TrTe 取 GSE39445 充分睡眠臂，V1 取 GSE48113 与褪黑素同相的对照臂，V3 独立确认使用 GSE113883。各研究的采样安排、测量平台和读出条件由此可以追溯。[固定 RData](https://github.com/pepperhuang/TimeMachine/blob/122d095d147557e20842cca55eb454d42b589375/data/TMexampleData.Rdata) · [作者再分析](https://pmc.ncbi.nlm.nih.gov/articles/PMC10801856/) · [本轮协议](circadian/PROTOCOL.md)

本地 PowerShell 使用装有 NumPy、SciPy、pyreadr 及其 pandas 依赖的 Python。转换逐样本计算表达秩，保留 accession、供体、研究、当地采样时刻及生理相位 CPhrs。测试时从起点 RNA 推断相位，独立生理读数用于评价和额外信息对照。

```powershell
$study = 'D:/cell/projects/LatentCellWorld/research/time-and-duration/2026-12-02-latent-time10'
$transfer = 'D:/cell/remote/lcw_latent_time10_20261202'
$source = Join-Path $transfer 'TimeMachine/data/TMexampleData.Rdata'
Get-FileHash -LiteralPath $source -Algorithm SHA256
python -B "$study/circadian/prepare.py" "$source" "$transfer/circadian-panel.npz"
python -B "$study/circadian/prepare.py" "$source" "$transfer/confirmation-panel.npz" --confirmation
```

## 五、全血的服务器训练与独立确认

将上述两份同名面板放入服务器的 `$inputs`。第一步在 TrTe 研究的训练供体拟合，用其开发供体选参，然后评价 V1。第二步引入单独的强直达对照，沿用第一步冻结的世界模型配置，在 V3 作跨研究确认。两份输出各自保留完整预测。

```bash
"$py" -B "$study/circadian/study.py" --panel "$inputs/circadian-panel.npz" --out circadian-run
"$py" -B "$study/circadian/strong_direct.py" --panel "$inputs/confirmation-panel.npz" --frozen circadian-run/frozen.json --original circadian-run/scores.json --out blood-confirm
```

## 六、全血的本地独立复核

首次运行的本地归档按下列命令读取。传输目录下 `v1-run` 含 V1 两个面板的预测数组、`scores.json` 和 `frozen.json`，`strong-run` 含 V1 与 V3 共四个预测数组。研究目录 `circadian` 保留 `strong-scores.json`、`strong-frozen.json` 和 V1 的 `frozen.json`。重做服务器实验时，可把 `circadian-run` 与 `blood-confirm` 分别完整传回；确认程序要求 `--scores` 所在目录同时提供这两份冻结记录。

```powershell
python -B "$study/circadian/verify.py" --source "$source" --panel "$transfer/circadian-panel.npz" --run "$transfer/v1-run" --out "$transfer/v1-recheck.json"
python -B "$study/circadian/verify_confirmation.py" --source "$source" --run "$transfer/strong-run" --scores "$study/circadian/strong-scores.json" --out "$transfer/confirmation-recheck.json"
```

这一步从原始 RData 重做样本归属、表达标准化、查询配对和按供体汇总的评分，可与 [V1 复核结果](circadian/verification.json) 和 [V3 确认复核](circadian/confirmation-verification.json) 比较。
