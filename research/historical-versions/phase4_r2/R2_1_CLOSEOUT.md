# R2.1 合成误差归因阶段回执

日期：2026-11-30。R2.1 在远程 CPU FP32 环境完成 seeds 7、17、29。原始逐测试条件结果、检查点、运行日志和逐文件 SHA-256 收据位于 `results/r21_full/` 与 `manifests/r21_remote.sha256`。

## 已测结果

- RNA mean + Ridge（S01）测试均值 RMSE 为 0.2642。PCA + Ridge（S04）为 0.2663。v5 latent + Ridge 直接在 RNA 空间读出（S05）为 0.2709。
- v5 latent + Ridge 在 latent 空间后经冻结 Decoder 读出（S07）为 0.3299，v5 MLP（S08）为 0.3651，原 Predictor + Flow（S10）为 0.4909。以上为三个 seed 的等权均值，具体逐 seed 和逐测试行见 `results/r21_summary.csv` 与 `rows.csv`。
- 真实终点 Oracle O1/O3 的 RMSE 均值为 0.1569，预测 anchor 加真实 residual 的 O4 为 0.4789，预测 anchor 加 Flow residual 的 O5 为 0.1687。该差异把 anchor 误差与 residual 误差分开，但 O4/O5 只作事后诊断。
- 固定 anchor 的分布评分中，S10 的 Energy 均值为 0.2621，经验 residual 为 0.2759，高斯 residual 为 0.2785。中心化 Flow 的 marginal Energy 为 0.1850，经验 residual 为 0.1982，高斯 residual 为 0.2049。`flow_iid` 是独立采样诊断，不能替代配对比较。

## 阶段判断

这组抽象数据支持三个有限判断。其一，当前冻结 v5 latent 经 Decoder 读出的预测误差高于 RNA Ridge，说明 R2.1 中未观察到自主 latent 的额外预测收益。其二，S07/S08 弱于 S05，表明在该检查点和预算下，Decoder 读出及原 Predictor 结构均是主要误差来源的竞争性解释。其三，Flow 的固定 anchor 分布评分优于本实验的高斯和经验 residual，但预测 anchor 的 RMSE 仍很高，因而不能把它解释为整体终点预测已改善。

这些结果不能外推到 Cuomo、Jerber 或 Parse。当前脚本尚未完成梯度范数、参数更新量和完全交叉 anchor×residual 诊断，也未包含匹配的无条件神经 Predictor 训练。R2.2 静态表征和 R2.3 真实观察群体 Probe 必须继续。

## 2026-11-30 复核更正

O5 使用真实终点 latent mean 加预测 Flow residual。原文把中心写成预测值。S10 才使用预测中心加同一 Flow residual。请以脚本定义和 [误差归因](ERROR_ATTRIBUTION.md) 的交叉表为准。
