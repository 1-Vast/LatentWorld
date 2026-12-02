# 服务器归档与复核

本研究的目录为 `/root/autodl-tmp/lcw_predictive_branches_20261202`。训练、真实数据推理和对归档预测的数值核验均在指定服务器进行。低秩矩阵、单线程 PyTorch 与 NumPy 的工作量适合 CPU。本地项目保留代码、研究协议、汇总指标和核验回执。原始数据来源及主要使用的本地服务器归档如下。

| 内容 | 位置 |
|---|---|
| LARRY 原始 Matrix Market、早期版本切片与两套发育群体输入 | `/root/autodl-tmp/lcw_three_tests_20261202a` |
| 冻结 Transformer、培养参考与既有研究 | 上述目录下的 `project/research/2026-12-02-core-integration/architecture`，以及 `/root/autodl-tmp/lcw_time_adapter_20261202b` |
| 重选基因的 44 克隆外折面板 | 新研究的 `fresh.npz`。基因选自与 44 个查询分离的 2,178 个起始克隆，3,711 个 D2 细胞 |
| 克隆权重、逐克隆中态和终点、匹配直达对照 | `results/candidates`、`results/historical.npz`、`results/oof*.npz`、`results/matched` |
| 20 轮时间校准、开发及留出概率、WOT 配置迁移 | `results/phase` |
| 两步状态与阶段配对、实测中态重启 | `results/time` |
| ERK 的分钟数据来源 | `/root/autodl-tmp/lcw_stages_20261202/research/2026-12-02-staged-world/sequence/durations.npz` 与 `/root/autodl-tmp/lcw_state_reuse_20261202/pulses/{panel,complement-panel}.npz`，新预测及权重位于 `results/external` |

在上述新研究服务器目录执行以下检查。解释程序的本地相对路径与服务器一致。紧凑评分在本地文档相邻目录。完整的权重、样本级预测和历史训练档案在服务器保留。

```bash
export PATH=/root/miniconda3/bin:$PATH
export PYTHONPATH=/root/autodl-tmp/lcw_server_rollout_20261201/deps:/root/autodl-tmp/lcw_three_tests_20261202a/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
archive=/root/autodl-tmp/lcw_three_tests_20261202a
adapter=/root/autodl-tmp/lcw_time_adapter_20261202b
python phase/verify.py --archive "$archive" --out results/phase
python time/verify.py --archive "$archive" --adapter "$adapter" --out results/time
python verify.py --historical "$archive/larry.npz" --panel fresh.npz --out results
python aggregate.py --historical "$archive/larry.npz" --panel fresh.npz --results results --matched results/matched --out results
```

时间头训练入口是同目录的 `phase/run.py`，参数与其复核脚本相同。用 `time/run.py` 先生成中态打散路径，再执行 `phase/transfer.py --wot "$archive/wot.npz" --time results/time --phase results/phase` 复验跨条件锁定配置。克隆训练用 `run.py`，匹配直达另见专门协议。外部脉冲脚本使用 `--durations --first --second --out`。[对照协议](MATCHED.md) · [脉冲协议](external/PROTOCOL.md) · [生产入口及冻结权重回放](time/INTEGRATION.md)

原始实验中，脉冲面板的 LBFGS 在服务器旧版 PyTorch 上要求连续梯度内存，已修正参数布局后重新训练。时间复核对真实时长采用双精度，修正单精度日期差分后保持原核验阈值。克隆 105 份权重都重新载入并复现了开发预测。新时钟的实际 Transformer 回放及服务器物理时间文件的 5 项测试通过，完整项目本地通过 121 项测试。[时间回执](phase/verification.json) · [时段配对回执](time/verification.json) · [克隆逐轮回执](results/rounds.json) · [ERK 回执](external/verification.json)
