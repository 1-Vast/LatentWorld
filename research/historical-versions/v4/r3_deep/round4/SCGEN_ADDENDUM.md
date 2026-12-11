# scGen 变分基线补充实验

在原第 4 轮的相同 264 个处理井、同板对照、分组、训练井及独立重复验证下，补跑 scGen 变分目标和潜空间位移。补充实验使用后验对角高斯、重参数化采样、平方重建误差和标准正态 KL 散度。目标为 `0.5 × (重建误差 + 0.00005 × KL)`。预测按每个已记录药物和浓度汇总训练处理井潜均值与匹配对照潜均值之差，并加到留出井的对照编码后解码。另测源对照跳连版本，用观测对照加解码位移 `D(z+Δ)−D(z)`，剥离直接重建的参考偏差。目标和位移算法依据 scGen 官方仓库固定提交 `d79e1f04233c30f9a4eb5b8d57718127909807d7`。 [论文](https://doi.org/10.1038/s41592-019-0494-8) · [官方 VAE 目标](https://github.com/theislab/scgen/blob/d79e1f04233c30f9a4eb5b8d57718127909807d7/scgen/_scgenvae.py#L114) · [官方潜空间位移](https://github.com/theislab/scgen/blob/d79e1f04233c30f9a4eb5b8d57718127909807d7/scgen/_scgen.py#L79)

这是井均值输入的 PyTorch 重实现。每折训练矩阵有 88 条处理井均值与 88 条条件匹配参考，参考在同板内复用。隐藏层宽 64，采用两层 LeakyReLU、批归一化与 0.1 Dropout，潜维 10，训练预算、学习率、种子和验证选步沿用本轮全批模型。官方单细胞版本的默认隐藏宽为 800，并依赖 scvi-tools 和 AnnData。当前环境未安装 scgen 或 scvi-tools。这个适配便于在相同预测信息下比较方法，也使结果仅适用于井均值任务。

| 方法 | A549 RMSE | K562 RMSE | MCF7 RMSE | 等权 RMSE | 位移余弦 |
|---|---:|---:|---:|---:|---:|
| 同板对照持久性 | 0.13498 | 0.15239 | 0.10882 | 0.13206 | 0.00000 |
| 交互 Ridge | 0.13489 | 0.15320 | 0.11241 | 0.13350 | 0.14795 |
| 同条件表达均值位移 | 0.15517 | 0.17420 | 0.14416 | 0.15785 | 0.11790 |
| scGen VAE 直接解码 | 0.39632 | 0.35050 | 0.40938 | 0.38540 | 0.10184 |
| scGen VAE 参考跳连 | 0.16324 | 0.16848 | 0.14104 | 0.15759 | 0.05025 |

使用对照跳连后，VAE 的 RMSE 从 0.38540 降至 0.15759。重建通路会影响留组绝对端点，缩小该通路造成的偏差后，变分空间位移与表达空间均值位移接近。VAE 两臂在三个独立细胞系都高于持久性和交互 Ridge。所有 1,584 行均能由保存的预测和源档案复算。极端值替换留组标签后，18 组验证选步及预测保持逐元素相同。 [回执](scgen_validation/result.json) · [逐井结果](scgen_validation/unit_scores.csv) · [执行代码](scgen_vae.py)

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scgen_vae.py --data wells.npz --out scgen_replay
python -B scgen_vae.py --data wells.npz --out scgen_blind_replay --swap-test-labels
```
