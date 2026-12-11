# 复现入口和执行位置

本轮所用 22 页 PDF 的 SHA-256 为 `8d8c529af296728994253be98b3aabd3410407269867b4c8789eaf313f0ad575`。主要训练、两项新来源的封存预测和计分，以及 ERK、IRIS、原生 v4 和功能评分均在用户指定的服务器执行。数据处理、绘图、额外诊断和独立复核同时使用本地工作站。每种证据按原实验自己的统计单位解释。

| 内容 | 复现入口 | 服务器目录 |
| --- | --- | --- |
| 十轮与同标签直达、子空间分解 | [开发、冻结、评分与核验](dynamics/REPORT.md) | `/root/autodl-tmp/lcw_v5_report10_dynamics` |
| 五种子共享神经转移 | [配置与执行命令](dynamics/neural/REPRODUCE.md) | 上述目录的 `neural/` |
| 已知阶段的异板增量与观测更新 | [两个实验的命令](known-stage/REPORT.md) | `/root/autodl-tmp/lcw_v5_knownstage_20261203` |
| 两项新成肌来源 | [冻结模型与评分接口](dynamics/EXTERNAL.md) · [来源及预测锁](external/REPORT.md) | `/root/autodl-tmp/lcw_v5_report10_20261203/external` |
| ERK、IRIS 和 WM989 | [实测数据、输入和验证](history/REPORT.md) | `/root/autodl-tmp/lcw_v5_report10_20261203/history` |
| v4 原生路径 | [探针实现](native/probe.py) · [输入文件指纹](native/scores.json) | 上述根目录的 `native/` |
| 活率和决策损失 | [复算程序](function/evaluate.py) · [冻结的历史预测](function/archive-predictions.csv) | 上述根目录的 `function/` |

原生探针复用[此前的输入读取与岭拟合函数](../../../midpoint-state/2026-12-02-response-memory/native/native_memory.py)。研究根目录为当前文件所在目录，源码库根另用 `checkout` 明确指定。归档服务器用 Python 3.10 及该项目既有的 NumPy、SciPy、PyTorch 环境。

```sh
old=/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration/production
core=/root/autodl-tmp/lcw_v4_integration_20261202/release
python native/probe.py --core "$core" --prior "$checkout/research/2026-12-02-response-memory/native" --archive "$old/inputs/edges.npz" --checkpoint "$old/artifacts/base.pt" --out native/
python function/evaluate.py function/archive-predictions.csv function/scores.json
python external/middle_check.py
python verify.py
python figure.py
```

新来源的计分复核用 pandas 独立重做秩变换、群体聚合、模型身份和每种方法的 RMSE；原生实验从逐供体数组复核，功能实验从作者方案的冻结预测表复核。[复核回执](verification.json) 含三部分的 44 项检查。另见[线性十轮](dynamics/verification.json)、[五种子神经模型](dynamics/neural/verification.json)、[已知阶段和观测更新](known-stage/REPORT.md)、[历史与分支](history/verification.json)。这些是计算复核数目，不增加生物样本数。服务器调用与传输清单另存于本机 `D:/cell/remote/lcw_v5_report10_20261203`、`D:/cell/remote/lcw_v5_report10_dynamics` 和 `D:/cell/remote/lcw_v5_knownstage_20261203`。
