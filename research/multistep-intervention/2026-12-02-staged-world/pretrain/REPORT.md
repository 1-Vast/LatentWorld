# Stage 1A 遮蔽预训练与 RNA-only 未来预测

30% RNA 遮蔽降低了真实 RNA＋ATAC 数据的遮蔽重建误差。scTIE 的开发 RMSE 从 0.7752 降至 0.7370，健康人 PBMC 从 0.7636 降至 0.7117。真配对提高了 DynaVelo 同期 chromVAR motif 推断，10% 真锚点的 RMSE 为 0.7692，同预算错配为 1.7553。在 scTIE 和 PBMC，组合对齐提高了相对独立编码器的同期 ATAC 表现，直接 RNA 岭回归在相同锚点预算下误差更低。仅用 RNA 部署时，配对预训练未改善 scTIE 第 6 天或人类 Cuomo、Jerber 的实测后续群体表达。 [冻结协议](PROTOCOL.md) · [scTIE](evidence/sctie.json) · [PBMC](evidence/pbmc.json) · [DynaVelo motif](evidence/dynavelo_motif.json) · [人类迁移](evidence/pbmc_transfer.json)

## 数据与切分

| 数据 | 测量与用途 | 隔离单位和输入 |
|---|---|---|
| scTIE，GSE223041 | 小鼠 R1 胚胎干细胞有序分化系列。七份 Cell Ranger 文件有同细胞 RNA 与实测 ATAC 峰，构成 128 个共享 5 kb 区间读出。 | 每份 1,024 细胞。第 2 天重复 1、2 和第 4 天重复 1 拟合，另两份早期样本开发，第 6 天两份样本完全留出。GEO 只标记各日的重复编号，培养系列和跨日细胞均无对应键。以样本群体均值为时序评价单位。 [原文](https://doi.org/10.1101/gr.277960.123) · [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223041) |
| 健康人 PBMC3k | 官方 10x Multiome 计数。2,714 个同细胞 RNA＋ATAC 条码，单供体静态确认。 | 同一个供体按固定行号 1,357／678／679 切分。主分析读 256 个 RNA 基因；另以三研究共有的 247 个精确人 Ensembl ID 重训，用于冻结迁移。 [10x 数据](https://www.10xgenomics.com/datasets/pbmc-from-a-healthy-donor-granulocytes-removed-through-cell-sorting-3-k-1-standard-1-0-0) |
| DynaVelo Figshare v1 | 同细胞已处理 RNA 和实测 ATAC 提取的 chromVAR motif 活性 `X`。用命名基因和 128 个共同 motif 进行同期估计。 | 三个制备样本各抽 1,024 个细胞。Arid1aHomoC2 拟合、Arid1aHomoM1 开发、Arid1aHetM3 测试，分别核对了 6,272、5,940、6,716 个完整条码集合。作者公开的这三套成对文件属于非 WT 制备，只分析各自已观察快照。 [原文](https://doi.org/10.1038/s41587-026-03348-1) · [出版数据](https://doi.org/10.6084/m9.figshare.29169602.v1) |
| BMMC CITE-seq，GSE194122 | 同细胞 RNA＋ADT，提供蛋白模态的静态检验。 | site1、2 训练，site3 开发，site4 测试，前两组排除测试供体。 [GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122) · [源矩阵提取](../../../time-and-dynamics/2026-12-02-joint-dynamics/state/prepare.py) |
| Cuomo、Jerber | 人类 RNA 群体表达，按原档案匹配的培养和实际采样时序评价。 | Cuomo 拟合 62 条历史，三组留出培养共 18 条。Jerber 用连接分量 `pool10` 拟合 143 个供体，`pool1` 留出 7 个供体，并排除供体重叠。两个面板先前已在项目中评估。 [Cuomo 原文](https://doi.org/10.1038/s41467-020-14457-z) · [Jerber 原文](https://doi.org/10.1038/s41588-021-00801-6) · [前序切分](../../../state-prediction/2026-12-01-server-rollout/dynamics/PROTOCOL.md) |

scTIE 与 PBMC 的 ATAC 数值来自峰计数，位点按中点投影到固定 5 kb 区间。训练集限定区间集合和排序，scTIE 七份样本均覆盖选出的 128 个区间与 256 个 RNA 基因。RNA 和 ATAC 各按全模态每细胞总量归一，再作 log1p。冻结模型只读取样本 RNA。组均值对齐使用训练库标识，PBMC 仅有一组。来源文件哈希、样本数量和面板可用列均已记录。 [数据清单](evidence/sources.json) · [面板回执](evidence/panels.json)

## 十轮实测与决策

各轮在相同训练细胞、RNA 输入和 24 维潜变量预算下拟合。表中遮蔽 RMSE 是三种子均值，RNA→ATAC 是三种子预测集成对实测同期 ATAC 的 RMSE。scTIE 两次第 6 天测量等权。破折号表示该轮无第二模态解码器。

| 轮次 | 改动 | scTIE 遮蔽 RNA 开发 | scTIE 同期测量 | PBMC 遮蔽 RNA 开发 | PBMC 同期测量 | scTIE 第 6 天 RNA |
|---|---|---:|---:|---:|---:|---:|
| P01 | RNA 无遮蔽 | 0.7752 | — | 0.7636 | — | 0.6249 |
| P02 | RNA 遮蔽 30% | **0.7370** | — | **0.7117** | — | 0.8515 |
| P03 | RNA 遮蔽 50% | 0.7495 | — | 0.7368 | — | 1.1219 |
| P04 | RNA 与 ATAC 独立拟合 | **0.7370** | 0.9898 | **0.7117** | 1.0811 | 0.8515 |
| P05 | 仅对齐分层均值 | 0.7380 | 0.9094 | 0.7124 | 1.0253 | 0.9529 |
| P06 | 再对齐分层方差 | 0.7382 | 0.8940 | 0.7118 | 1.0239 | 0.9975 |
| P07 | 10% 真配对锚点 | 0.7420 | 1.3685 | 0.7137 | 1.0585 | 0.9234 |
| P08 | 10% 锚点同组错配 | 0.7412 | 1.1887 | 0.7151 | 1.2467 | 0.9332 |
| P09 | 全部真配对锚点 | 0.7410 | 1.3483 | 0.7155 | 1.0734 | 0.8848 |
| P10 | 10% 真配对加分层均值 | 0.7447 | **0.8806** | 0.7152 | **0.9590** | 1.1050 |
| 对照 | 10% 真配对直接 RNA 岭 | — | 0.8752 | — | 0.9498 | — |
| 对照 | 10% 锚点错配直接 RNA 岭 | — | 0.9008 | — | 1.0144 | — |
| 对照 | 全配对直接 RNA 岭 | — | 0.8774 | — | 0.9417 | — |
| 对照 | 当前实测 RNA 持久性 | — | — | — | — | 0.2919 |
| 对照 | 第 4 天训练样本均值 | — | — | — | — | **0.2739** |
| 对照 | 全 RNA 直接延续阶段位移 | — | — | — | — | 0.6070 |
| 对照 | 24 维 RNA PCA 延续阶段位移 | — | — | — | — | 0.6044 |

P01→P03 将 30% 定为这两个面板的遮蔽默认值。P04 与 P02 的每个种子 RNA 权重 SHA-256 完全相同，确认辅助边际拟合本身不会给 RNA 编码器提供对齐信息。P05、P06 显示群体对应改善无对应的同期跨模态读出。P07 与 P08 使用相同的 RNA 与 ATAC 锚点集合和优化预算，方向随数据改变。P09 增加配对数量也未系统改善潜坐标解码。P10 在神经候选中改善两个数据集的同期读出，直接 RNA 岭的对应信号仍更强。同期对照由训练锚点及预留开发样本选岭强度。 [scTIE 逐轮与逐样本](evidence/sctie.json) · [PBMC 逐轮](evidence/pbmc.json)

进一步限缩训练预算时，仅在可用锚点内部逐个留一选择直接 RNA 岭强度。scTIE 的 306 真锚点、PBMC 的 136 真锚点和 BMMC 的 160 真锚点都复现主表中的正则强度和留出误差。这个对照使用与候选相同的真配对预算，标准化仍使用各模态训练边际。 [锚点内复算](evidence/anchor-budget.json)

### BMMC 蛋白复核

训练、开发、测试分别为 1,600、800、1,200 个细胞。160 个同细胞锚点的 P07 在三个留出供体上宏平均 RMSE 为 0.77954，接近相同锚点直接 RNA 岭的 0.77957。P08 错配锚点为 0.96008，完全独立 P04 为 0.94065。使用全部 1,600 个真锚点，P09 为 0.77829，全配对直接岭为 0.72753。P07 相对 P08 在全部三个供体方向一致。这个跨模态样本提供蛋白预测的配对证据。 [BMMC 逐轮、逐供体](evidence/bmmc.json)

### DynaVelo 真配对 motif 复核

| 轮次 | RNA 30% 遮蔽开发 RMSE | 仅用 RNA 预测同期 motif RMSE |
|---|---:|---:|
| P01 | 1.0472 | — |
| P02 | 1.0224 | — |
| P03 | 1.0448 | — |
| P04 完全独立 | 1.0224 | 1.3491 |
| P05 群体均值 | 1.0216 | 1.2671 |
| P06 群体均值与方差 | 1.0234 | 1.3554 |
| P07 102 个真锚点 | 1.0352 | 0.7692 |
| P08 102 个错配锚点 | 1.0368 | 1.7553 |
| P09 1,024 个真锚点 | 1.0341 | 0.7027 |
| P10 102 个真锚点＋群体均值 | 1.0358 | 0.8398 |
| 参照 102 个真锚点直接 RNA 岭 | — | 0.7731 |
| 参照 1,024 个真锚点直接 RNA 岭 | — | 0.7192 |

在这一组固定制备样本上，真锚点优于同预算错配。神经候选的同期 RMSE 小幅低于同预算直接 RNA 岭。留出单位只有一个生物制备样本。作者在发布文件中对 motif 先进行 RNA 相关筛选与近邻平滑，因此这项对照限于作者处理后读出，无法独立估计生 ATAC 的预测增益。作者处理输入也没有实测后续单细胞轨迹。 [逐轮结果](evidence/dynavelo_motif.json) · [原文 motif 方法](https://www.nature.com/articles/s41587-026-03348-1#Sec18)

## 已冻结表示的实测未来

scTIE 使用两份第 2 天训练均值与一份第 4 天训练均值确定一次潜位移，将该位移应用到另一个实测第 4 天 RNA 样本。预测第 6 天两个群体均值，无跨日个体拼配。RNA 遮蔽误差较低的 P02 在第 6 天两份重复的 RMSE 为 0.8530 和 0.8500，均高于第 4 天训练均值给出的 0.2761 和 0.2716。这个结果限制了用一期位移作后期外推的主张，也显示重建误差作为学习动力学的单一验收标准不够。 [开放预测](evidence/sctie-day6.npz)

| 留出 RNA 面板 | 持久性 | 全 RNA 岭 | 目标训练 PCA＋岭 | P02 冻结 | P07 真锚点冻结 | P08 错配冻结 |
|---|---|---|---|---|---|---|
| Cuomo D1／D2／D3 | 0.3771／0.5844／0.6539 | **0.2307／0.2616／0.2791** | 0.2318／0.2630／0.3421 | 0.3742／0.5776／0.6713 | 0.3723／0.5823／0.6590 | 0.3777／0.5910／0.6787 |
| Jerber D30／D52 | 0.4189／0.4324 | 0.1397／**0.1212** | 0.1821／0.1526 | 0.3835／0.3232 | 0.3841／0.3366 | 0.3934／0.3466 |

各组 RMSE 先在对应组内的全部基因和历史上计算，表中按培养实验或供体等权。Jerber 的 D30 训练阶段均值为 0.1303，D52 为 0.1226。所有迁移臂都只读实测起点，目标训练数据估计输入尺度、转移参数和正则化。主比较始终冻结 PBMC 来源编码器与解码器。 [Cuomo 逐组预测](evidence/pbmc_transfer-cuomo.npz) · [Jerber 逐组预测](evidence/pbmc_transfer-jerber.npz) · [冻结权重](evidence/pbmc_transfer-frozen-rna.npz)

追加试验在每步加回目标训练群体的 RNA 阶段均值位移，在冻结潜空间只拟合个体居中差分。P07 从 0.3723／0.5823／0.6590 降至 0.2509／0.2936／0.3064（Cuomo），Jerber 从 0.3841／0.3366 降至 0.1697／0.1603。两者仍高于全 RNA 岭。该机制试验使用已经打开的评价集。两类误差均表明协议下的真实锚点有同期对应信息，但源预训练表达的个体方向未带来可验证的未来增益。 [后续协议](FOLLOWUP.md) · [逐组机制结果](evidence/aligned-shift.json)

## 复现

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B code/acquire.py
python -B code/prepare.py
python -B code/prepare_motif.py
python -B code/run.py sctie pbmc bmmc pbmc_transfer dynavelo_motif
python -B code/mechanism.py
python -B code/anchor_budget.py sctie pbmc bmmc pbmc_transfer dynavelo_motif
python -B code/verify.py
```

首次从计数重建需取 454,623,656 字节的官方矩阵。DynaVelo 成功会话按位置读取 187,972,256 字节。对每个范围核查 `206` 和 `Content-Range`，保存范围哈希，与全文件校验分别记录。首次读入其中一个 RNA 范围返回临时 403，更新请求后读通。紧凑发布包包含五个训练面板、冻结权重、评分数组和回执，直接复用已发布的 Cuomo、Jerber、BMMC 历史聚合包。运行 `code/run.py` 起可重跑打包面板。 [输入清单](evidence/sources.json) · [motif 切片回执](evidence/motif-ranges.json) · [发布清单](release-manifest.json)

训练轮次在本地 CPU 运行 48 个 epoch、三个独立种子。软件为 Python 3.14.4、PyTorch 2.12.0+cpu、NumPy 2.4.4、SciPy 1.17.1、scikit-learn 1.8.0、h5py 3.16.0。逐组 RMSE 可用存档数组复算。`code/verify.py` 默认只读，显式 `--write-receipt` 才覆盖验证回执。 [验证回执](evidence/verification.json) · [验证脚本](code/verify.py)
