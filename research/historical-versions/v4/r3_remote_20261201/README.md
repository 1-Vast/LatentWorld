# R3 远程增补验证

2026 年 12 月 1 日在用户指定的服务器上完成两个既有数据对照。空间任务改变了目标通道的可见范围，时序任务改变了相同观测预算下的历史信息配置。沿用已参与前序研究的留出数据，结论按探索性诊断解释。

## Xenium 整切片遮蔽

沿用 R2 的三张脑组织切片、三个基因掩码与冻结图。每次留出一张切片评分，另两张训练。每个掩码隐藏 52 个目标基因，中心和八个参考邻居只可读取其余 212 个基因。每个细胞的归一化深度也只使用这 212 个基因。正则系数按标准化后平均平方目标定义，主比较固定为 0.01，同时给出 0.001、0.1 的敏感性结果。

| 主比较 | Alzheimer 切片 | Glioblastoma 切片 | healthy 切片 | 等权平均 |
|---|---:|---:|---:|---:|
| 中心表达 | 0.81823 | 0.84380 | 0.86045 | 0.84083 |
| 中心和真实邻域均值 | 0.81376 | 0.84067 | 0.86180 | 0.83874 |
| 中心和匹配重连邻域均值 | 0.81899 | 0.84543 | 0.86434 | 0.84292 |
| 真实邻域均值加中心邻域逐基因乘积 | 0.81323 | 0.85568 | 0.86550 | 0.84480 |
| 匹配重连均值加中心邻域逐基因乘积 | 0.82056 | 0.86975 | 0.87087 | 0.85372 |

真实邻域均值相对纯中心降低 0.25% RMSE，9 个切片与掩码组合中 4 个改善。正则变化后总体改善约 0.21% 至 0.48%。乘积项在主正则下增加误差，更强的正则使结果接近纯中心。该模式与乘积项对正则敏感相符。9 折均通过目标通道替换检查和图度数、代理组成核验。重连保留的原边不到 0.2%，且显著拉长边长，因此该对照反映真实局部邻域与匹配重连的差异。切片、供体和病理背景在样本中对应，评价仅涵盖静态补全。

[运行脚本](spatial/run.py) · [服务器回执](spatial/evidence/result.json) · [135 条分组评分](spatial/evidence/scores.csv) · [服务器日志](spatial/run.log) · [R2 冻结图清单](../../phase4_r2/results/continuation/spatial_matched/receipt.json)

## Cuomo 等预算时序历史

固定同一份当前样本，比对加入等量上一阶段样本和加入等量同日互斥样本。Day 0、1 预测 Day 3 的主对照中，历史输入和合并同日输入的源参考头 RMSE 分别为 0.29517 和 0.27676，三个留出分量上历史输入的误差均更高。与容量相同的同日双输入相比，历史输入仍有 0.63% 的改善。历史相对同日合并的劣势在两项次要时间对和预设主任务正则敏感性检查中延续。时间任务评估群体均值，三个分量已用于项目开发。

[冻结协议](temporal/PROTOCOL.md) · [对照与复现报告](temporal/REPORT.md) · [服务器回执](temporal/server_evidence/result.json) · [14,256 条逐背景评分](temporal/server_evidence/unit_scores.csv)

## 环境和产物核验

远端基础 Python 缺 `h5py` 和 `scipy`。使用服务器已有的 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`，两项计算均使用 CPU。空间图和数据按 R2 清单核对哈希，时序输入按冻结档案清单核验。两路产物启动目录为 `/root/autodl-tmp/lcw_r3_remote_20261201`。本地复跑与服务器的最大绝对 RMSE 差为空间 `7.77×10⁻¹⁶`、时序 `1.67×10⁻¹⁶`，传回的脚本、回执和评分文件与服务器 SHA-256 一致。

空间复跑命令在服务器的 `spatial` 子目录运行。

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python -B run.py \
  --data /root/autodl-tmp/datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad \
  --manifest /root/autodl-tmp/latentcellworld_phase4_r2_20261130/continuation/spatial_matched/receipt.json \
  --out replay
```

真实时空扰动终点与机制双向交换仍需一套同时提供时间端点和可信源图、且可独立训练与互换的观察环境。这两次验证保留了已有预测主路径的证据边界。
