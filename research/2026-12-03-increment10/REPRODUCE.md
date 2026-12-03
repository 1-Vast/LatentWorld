# 复现训练、独立板检验及 48 小时评分

训练服务器目录为 `/root/autodl-tmp/lcw_increment10_20261203`，原始面板在 `source/`，主分析输出在 `runs/`，五个无重叠供体的联合留出培养在 `pooled/`。数据准备与远程传输的本机目录为 `D:/cell/remote/lcw_increment10_20261203`。本轮复用 [6b5e148 固定父版本](https://github.com/1-Vast/LatentWorld/tree/6b5e1488483f6d14fd700809d29cdc1fcb332285) 的原生时间参考、群体转移和上一轮基线。运行环境为 Python 3.10.8、NumPy 1.26.4、CPU 上的 PyTorch 2.5.1，单线程线性代数。开发、选择冻结和测试分开执行。训练集可读真实中态；开环预测接口只读起始 RNA。

## 不用原始表达矩阵也能核对的结果

从本研究目录运行。两个压缩包包含每折的原始角色、训练与开发选择、冻结参数、逐板/逐轨迹真值和预测。主包还保留各个面板在首次读取留出预测前的配置哈希。解包约 23 MB。样例中的 `pooled` 是五场共用同一模型时的独立测试。

```sh
mkdir -p archived
tar -xzf frozen-runs.tar.gz -C archived
tar -xzf grouped-models.tar.gz -C archived
(cd archived && sha256sum -c frozen-before-tests.txt && sha256sum -c mouse-freeze.txt && sha256sum -c muscle-freeze.txt && sha256sum -c pooled-freeze.txt)
python score.py archived/runs rebuilt-scores.json
python score.py archived/pooled rebuilt-pooled.json
python collapse.py archived/runs rebuilt-collapse.json
python ridge_control.py archived/runs rebuilt-ridge-control.json
python feature_groups.py archived/runs sources/ensembl-panel.json rebuilt-feature-groups.json
python audit_model_axes.py --model-runs archived/runs --out rebuilt-axes.json
```

在工作副本中从训练模型作一次正常的两步推理。输入与部署时相同，是按该折基因顺序处理的起点。每份板先在 64 基因内独立标准化，再取各板的等权均值。返回起始阶段后验、预测中态和 48 小时输出。

```python
import numpy as np
from increment import predict
from pathlib import Path

folder = Path("archived/runs/cuomo/expt_28")
with np.load(folder/"open_model.npz") as f:
    weights = dict(f)
with np.load(folder/"test.npz") as f:
    forecast = predict(weights, f["x0"])
    np.testing.assert_allclose(forecast["open"], f["open"], atol=1e-11)
```

## 输入及重新拟合

| 文件名（统一放 source/） | 输入及实物样本出处 |
|---|---|
| cuomo.npz | [Cuomo 数据获取与四时点物理板](../2026-12-03-reliability10/sources/human/DATA.md)，使用 cuomo-all-plates.npz。SHA-256 以 a55d0534 开头。 |
| adipose.npz、adipose_wide.npz、adipose_censored.npz | [GSE29182 与 FANTOM5 构建](sources/ADIPOSE.md)，[各文件的完整 SHA-256](sources/adipose-receipt.json) |
| muscle.npz、muscle_strict.npz、muscle_extended.npz | [6、7、8 个 C2C12 研究的实体样本、各自编号和清单](sources/cultures/README.md)，严谨主分析使用 7 研究文件 |
| mouse_adipose.npz | [3 个 3T3-L1 研究的 GSM](sources/cultures/mouse_adipose_samples.tsv) 与 [表达提取记录](sources/cultures/mouse_adipose_manifest.json) |

以下是操作一个留出实验及其基线的最短命令；去掉 `--fold` 会轮换全部合格培养。repo 指当前仓库根目录（含 src 及三个父研究目录）。用 `--study` 区分面板及输出；只有 Cuomo 使用旧版固定的基因。外部研究例子为 `--study muscle_strict --panel source/muscle_strict.npz`。单批外部保留时在两个阶段都明确传 `--reserve GSE69451 GSE151218`，脂肪为 `--reserve FANTOM5_hASC GSE29182` 并传相应面板；保存到独立输出目录即可避免覆盖。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
repo=$(cd ../.. && pwd)
python experiment.py develop --repo "$repo" --study cuomo --panel source/cuomo.npz --fold expt_28 --out rerun
python axis_gate.py develop rerun
python experiment.py evaluate --repo "$repo" --study cuomo --panel source/cuomo.npz --fold expt_28 --out rerun
python axis_gate.py evaluate rerun
feat="$repo/research/2026-12-03-reliability10/sources/human/previous-overlap.json"
python audit_increment.py --repo "$repo" --study cuomo --panel source/cuomo.npz --features "$feat" --run rerun --fold expt_28 --out check.json
python independent_change.py --mode loco --input source/cuomo.npz --features "$feat" --out independent-rebuilt.json
python reserve_cultures.py source/cuomo.npz pooled-split-rebuilt.json
python pooled_genes.py --model-runs archived/pooled --panel source/cuomo.npz --split pooled-split-rebuilt.json --out pooled-genes-rebuilt.json
```

服务器先从空输出目录分别重做两份分析：主分析及敏感性共 **53 个外折/面板、6,317 个数组**，五场共用冻结模型的验证为 **5 个外折、605 个数组**。两次执行的角色、决策、所有参数、真实值与预测均一致。两个批次复用了数据和模型，不能按 58 个独立生物学实验解读。[主分析回执](replay.json) · [五场回执](pooled-replay.json) · [原始板与逐路径独立重算](audit/cuomo.json)

归档 SHA-256 分别为 `cc0ff15099920c6ed425554fcb9eb8948801326bf491ec5e0e3e0b86092a15d9`（frozen-runs.tar.gz）和 `9e221b5678a7527b16d7ab25a397c2dd2eb760d72768c9d3773cfce3a3dabf24`（grouped-models.tar.gz）。
