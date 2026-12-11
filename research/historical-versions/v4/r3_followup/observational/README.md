# Cuomo Day 2 → Day 3 观测阶段预测

在 3 个独立测试分量上，RNA 均值加 PCA 协方差将 Ridge 的分量等权 RMSE 从 0.351128 降到 0.350090，相对改善 **0.30%**，在 2/3 个分量有改善。KRR 的相对改善为 **0.44%**，同样在 2/3 个分量有改善。两种读出都低于预先设定的 5% 实用效应参考。PCA 协方差与同维随机投影协方差相比，在三个分量上的 RMSE 都更低。

| 测试分量 | RNA Ridge | RNA + PCA 协方差 Ridge | RNA + 随机协方差 Ridge | PCA 相对 RNA 的 RMSE 降幅 |
|---|---:|---:|---:|---:|
| `Cuomo/expt_43` | 0.314389 | 0.310978 | 0.315647 | +0.003412 |
| `Cuomo/expt_44` | 0.352042 | 0.352793 | 0.353596 | −0.000751 |
| `Cuomo/expt_45` | 0.386953 | 0.386499 | 0.390000 | +0.000453 |
| 分量等权均值 | 0.351128 | 0.350090 | 0.353081 | +0.001038 |

| 读出 | RNA 均值 | RNA + PCA 协方差 | RNA + 随机协方差 |
|---|---:|---:|---:|
| Ridge | 0.351128 | 0.350090 | 0.353081 |
| KRR | 0.356344 | 0.354786 | 0.357349 |

源均值持久性基线为 0.497433，训练平均位移基线为 0.363736。RMSE 使用 Cuomo 发布的 log2(1+x) 尺度。上表的降幅按 RNA 基线减去 PCA 增量臂计算。

在筛选阶段前用全量 36,044 个细胞的供体、实验、测序板和样本标识构建连通分量。每个阶段至少 10 个细胞的 94 个群体对，按 70/6/18 划为训练、验证和测试，分别来自 1/1/3 个独立分量。两端按同一供体和实验聚合，模型用 Day 2 群体预测独立采样的 Day 3 群体均值。固定测量面板来自 R2 实测清单的前 256 个基因。8 个 PCA 轴只用训练 Day 2 细胞估计，两个协方差增量臂各有 36 个特征。一个训练分量、一个验证分量和三个测试分量支持探索性判断，报告保留全部测试分量的成对变化。

从 LatentCellWorld 项目根目录运行，输出选择新目录。实际执行环境为 Python 3.14.4、NumPy 2.4.4、SciPy 1.17.1。

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
python -B research/v4/r3_followup/observational/run.py --project . --out research/v4/r3_followup/observational/replay
```

冻结设计见 [protocol.md](protocol.md)，实际结果、选参、分量细节和 SHA-256 见 [result.json](evidence/result.json)。[逐记录测试 RMSE](evidence/unit_rows.csv) 可用 [predictions.npz](evidence/predictions.npz) 独立复算。[R3 源和终点摘要](evidence/observed_summary.npz) 与 [manifest](evidence/observed_summary.json) 可由原版 R3 加载器读取，归档 RNA 数值转换为自然对数单位。完整 ZIP 流式读取校验通过，11,231 行特征身份唯一。替换全部测试标签后选参与预测逐元素完全一致。另行读取归档并核验了全部证据哈希和逐记录 RMSE。
