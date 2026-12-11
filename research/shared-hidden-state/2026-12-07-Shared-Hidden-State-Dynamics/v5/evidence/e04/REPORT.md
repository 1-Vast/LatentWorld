# E04 静态单细胞表征预训练

E04 在一张 RTX 4090 上运行。主模型为 2,925,888 参数的残差编码器，宽度 256、4 层、状态维度 64，输入为 2,048 个冻结 Ensembl 基因。正式主检查点 `a2-full-s19/step-5000.pt` 完成 5,000 次 GPU 更新、3,200,000 次细胞输入、818,188 个唯一训练细胞。它供后续 D1/D2 迁移使用。静态任务对应当前 RNA 与组成性质。

## 数据与留出

| 来源 | 原始细胞数 | 合格训练细胞 | 训练供体 | 训练样本 | 纳入依据 |
| --- | ---: | ---: | ---: | ---: | --- |
| Tabula Sapiens 2.0 All Cells | 1,136,218 | 818,188 | 18 | 520 | primary、normal，样本与供体可识别 |
| AIDA Phase 1 Freeze v2 | 1,265,624 | 1,265,624 | 625 | 625 | primary、normal 的成人 PBMC，年龄 19–77 |
| HBCA global | 803,283 | 325,777 | 22 | 65 | primary、normal、平均风险的缩乳样本，排除预防性切除与对侧样本 |
| 三来源合计 | 3,205,125 | 2,409,589 | 665 | 1,210 | 研究、供体和样本联合索引 |

Tabula 验证集为 TSP4、TSP8、TSP25 共 224,712 个细胞、84 个样本。测试集为 TSP7、TSP12、TSP30 共 93,318 个细胞、54 个样本。供体和样本跨划分交集均为零。训练期间，固定验证探针使用 12,288 个按供体原比例抽取的细胞。独立静态测试用相同规则抽取另外 12,288 个测试细胞。AIDA 和 HBCA 仅进入扩展训练。跨研究供体 ID 采用研究前缀，三个数据集未报告共同招募关系。

从 H5AD `raw.X` 读取表达计数，按每个细胞所有非 ERCC 计数归一到 CP10k 并取 `log1p`。Tabula 与历史自然数据的已冻结特征轴逐位一致，Tabula 的 2,048 个基因均被测量。AIDA 与 HBCA 各缺 `ENSG00000233276`，训练通过测量掩码从输入和损失排除未测量基因。每个模型的基因均值和方差只用本臂训练数据估计。每批 640 细胞，80% 来自随机无放回遍历，20% 依次均匀抽供体、样本和细胞。规模子集由独立固定种子构造并相互嵌套。记录各步累计输入量以及唯一训练行曝光，所有估计均使用合法输入。

固定版本、链接、原始和派生矩阵 SHA-256、样本划分与面板顺序可见 `evidence/e04/` 中的 manifest、SHA-256、`*_sample_split.tsv` 与 `data_axis.tsv`。三个来源来自既有授权缓存。其数据发布与论文入口见 [Tabula Sapiens](https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5)、[AIDA](https://cellxgene.cziscience.com/collections/ced320a1-29f3-47c1-a735-513c7084d508)、[HBCA](https://cellxgene.cziscience.com/collections/48259aa8-f168-4bf5-b797-af8e88da6637) 和 [Census 数据重用条款](https://github.com/chanzuckerberg/cellxgene-census#reuse)。原始矩阵、模型与逐细胞预测留在远端。

## 比较设计与证据

- A0 为训练侧 100,000 细胞与完整 818,188 细胞两种 PCA-64，完整队列的 32 细胞袋程序/组成 RMSE 为 0.07600/0.04058。A1 为同架构随机初始化，每个种子使用相同的训练侧归一参数。A2 训练全观测 AE 和遮蔽 AE。A3 使用对角高斯 `q(z|x)`、标准高斯先验与重参数采样，目标中 KL 系数为 0.005，KL 按维度平均。A4 在相同遮蔽重建损失上迭加 JEPA 潜变量目标，明确使用互补基因掩码、各视图独立文库归一、EMA 0.99、停止梯度、方差下界正则和重建锚定。A5 为既有 SE-600M 检查点的冻结推理。其 2,043 个匹配基因使用发布方嵌入，性能按 8 细胞袋并列，公共预训练与图谱的重叠未知。该对照用于回顾性比较。模型部署受发布方非商业使用条款约束。有关适用条款见 [Arc State 模型授权](https://huggingface.co/arcinstitute/SE-600M/blob/5a9a80f44f7ce32ce57059933ef0d735d7c10ce5/MODEL_LICENSE.md)。
- A2 Tabula 主种子在第 100、1,000、5,000 步的供体留出标准化遮蔽 MSE 为 0.71290、0.62619、0.60710，状态有效秩由 8.47 提升到 21.70，64 个维度的边际方差均超过 0.01。100 步明显欠优化。A2 在 100,000、300,000、818,188 个训练细胞和相同 5,000 步下，三种子平均遮蔽 `log1p` RMSE 为 0.55392、0.55292、0.55241。规模增益随档位减小。固定数据、种子和架构的 20k 调度中，100、1,000、5,000、10,000、20,000 步的遮蔽 `log1p` RMSE 为 0.60864、0.56219、0.55202、0.54953、0.54790。以 818,188 个唯一细胞完成 12,800,000 次输入，后 10k 的边际改善为 0.00163。20k 档为单种子探索。
- 真实样本与组织定义每组，抽取两个互不重叠的 32 细胞袋。预测输入来自其中一袋，目标来自另一袋。独立读出只在训练供体拟合，验证供体用于正则选择。训练、验证、测试分别有 407、78、48 个样本—组织组。冻结程序评估使用 8 个项目已固定的基因程序和完整注释组成作为目标，三种聚合包括均值、均值加收缩标准差及低容量置换不变 Set Encoder。
- 测试集的 A2 种子 19 同样本距离 0.0408，对比错配样本 1.6473、PCA 同样本 0.0765、随机编码器同样本 0.2040–0.2201。均值线性读出得到程序/组成 RMSE 0.07783/0.04004，PCA 为 0.07583/0.04057，随机编码器为 0.09467–0.10647/0.04280–0.04503。预训练明显稳定了样本表示并改善随机初始基线，PCA 仍达到相当读出性能。在相同供体和组织的更严格对照中，共 46 个测试样本—组织组可与另一独立样本匹配。同一样本两袋距离为 0.04163，错配样本距离为 0.94393。程序和组成误差按供体记录。测试供体数仅 3 位，种子用于估计训练随机性。
- β-VAE 在 12,288 个测试细胞上每维 KL 为 1.434，全部 64 个维度通过边际方差阈值。其 256 维隐层、64 维后验均值和 64 维后验采样都做了独立读出。表示容量对照下需把隐层与完整状态的维度差计入解释。`probes_all.json` 含各读出数值。8 细胞袋对照中，SE-600M 程序/组成 RMSE 为 0.17232/0.05190，匹配 PCA 为 0.12259/0.04434，匹配 A2 为 0.12476/0.04441。该结果只覆盖缩减至 2,048 基因的输入视图。


| 训练来源 | 唯一训练细胞 | 更新 | 三种子遮蔽 log1p RMSE |
| --- | ---: | ---: | ---: |
| Tabula | 818,188 | 5,000 | 0.55241 |
| Tabula + AIDA + HBCA | 818,188 | 5,000 | 0.55797 |
| Tabula | 818,188 | 10,000 | 0.54951 |
| Tabula + AIDA + HBCA | 2,409,589 | 10,000 | 0.55321 |

三来源训练在同样细胞与更新预算下，将 Tabula 验证集 RMSE 提高了 0.00556。10,000 步时，扩展到 2,409,589 个可用细胞后仍高 0.00370，三个匹配种子方向一致。该影响限于 Tabula 同域验证。扩展模型种子 19 在 Tabula 测试集上得到程序/组成 RMSE 0.07857/0.04013，和只用 Tabula 的 0.07783/0.04004 接近。

探索结论为 `OPTIMIZATION_LIMITED`（100 步）与 `DATA_OR_OBJECTIVE_LIMITED`（现有 Tabula 同域遮蔽评价中的混合扩展）。容量是否为独立瓶颈留待匹配容量与真实时间监督对照。训练和数据规模曲线见 [E04 scaling.png](scaling.png)。三来源混合训练固定使用 Tabula 留出集，跨语料用原始 `log1p` RMSE 比较。标准化 MSE 的分母来自各自训练集，数值不宜用于跨语料排名。

## 复跑与检查点

远端实验根目录 `/root/autodl-tmp/lw_state_007/20261208/e04`。本地 `scripts/e04_*` 拷贝到远端 `code/`，`configs/e04_programs.json` 拷贝到 `code/e04_programs.json`。依赖 Python 3.10、PyTorch 2.5.1+cu121、NumPy、SciPy、h5py、scikit-learn。SE 路径另需项目已授权历史部署中的上游 Arc State 源码和既有 SE-600M 权重。

```bash
cd /root/autodl-tmp/lw_state_007/20261208/e04
py=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
c=/root/autodl-tmp/lcw_corpora_20261204
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$py code/e04_prepare.py --h5ad '/root/autodl-tmp/datatset/CELLxGENE Census/Tabula_Sapiens 2.0 _All Cells.h5ad' \
  --axis "$c/catalog/genes.tsv" --natural-axis "$c/large/temporal/edges.npz" --out data
bash code/e04_run.sh "$PWD"
$py code/e04_prepare.py --h5ad "$c/atlas/c838aec3-03ef-4398-b882-0e3912abfff0.h5ad" \
  --axis "$c/catalog/genes.tsv" --natural-axis "$c/large/temporal/edges.npz" --training-only --out data_aida
$py code/e04_prepare.py --h5ad "$c/atlas/0ba636a1-4754-4786-a8be-7ab3cf760fd6.h5ad" \
  --axis "$c/catalog/genes.tsv" --natural-axis "$c/large/temporal/edges.npz" --training-only --sample-column sampleID \
  --require-observation risk_status=AR --require-observation condition=reduction_mammoplasty --out data_hbca_ar
bash code/e04_mix.sh "$PWD"
$py code/e04_train.py --data data --out results/a2-full-s19 --steps 5000 --schedule-steps 5000 --seed 19 --resume
$py code/e04_probe.py --data data --results results --programs code/e04_programs.json --out results/probes_main.json
$py code/e04_collect.py --root "$PWD"
```

`e04_run.sh` 从空结果目录完成两段 smoke、正式训练和匹配臂。单臂重启可在对应命令附加 `--resume`，保留原始种子、算术精度、数据、GPU 数与学习率调度预算。24 步连续 smoke 与 12+12 步断点续训的权重、优化器和唯一曝光逐项相等。训练器实现 DDP 批次分片，当前 GPU 分配仅一张卡，实机验证范围为单卡。`latest.pt` 带模型和优化器状态，`step-*.pt` 保存固定阶段检查点。`training_summary.json` 链接完整训练日志与训练行和权重指纹。`MaskedCellEncoder(**checkpoint['config']).encode(x, visible)` 接受按冻结轴排列的 `log1p(CP10k)` 和可选的真实测量掩码，返回每个细胞的 64 维确定性状态。群体状态由真实观测细胞的状态汇聚生成。


SE-600M 的固定版本推理沿用历史部署，校验和见 `se600m_deployment.sha256`。复跑在符合发布方授权时使用已有的 `continuation/se600m_embed.py`。同一 `--bag-size 8` 和采样种子保证原生臂与 SE 的输入行逐个对应。

```bash
state_root=/root/autodl-tmp/latentcellworld_phase4_r2_20261130
export PYTHONPATH="$state_root/resources/embedding_compat:$state_root/resources/state-9bbfe78a434a55205e4de834e1ea99f85f7a3add/src"
$py code/e04_probe.py --data data --results results --programs code/e04_programs.json \
  --out results/probes_se600m.json --bag-size 8 --write-external-input results/se_input.h5ad
$py "$state_root/continuation/se600m_embed.py" --model "$state_root/resources/se600m" \
  --input results/se_input.h5ad --output results/se_output.h5ad --vectors results/se_vectors.npy
$py code/e04_probe.py --data data --results results --programs code/e04_programs.json \
  --out results/probes_se600m.json --bag-size 8 --external results/se_vectors.npy
```
