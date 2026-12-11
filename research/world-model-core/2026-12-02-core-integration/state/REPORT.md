# 当前 RNA、进度与辅助观测

把已归档的四个 Beta 时间头移入了仅用 NumPy 的冻结推理接口，保持训练时的按基因标准化、遮蔽、PCA 和输入层级。现有程序可对正确测量单位的当前 RNA 按基因名对齐；`population` 先按每个基因实测细胞求群体均值，`cell` 以有效细胞的 Beta 分布混合，输出平均条件方差加细胞间均值方差。旧权重未存层级元数据，载入时显式给出。四个既有面板的 168 个留出群体阶段的（均值、总方差）逐项核对，最大差 3.89×10⁻¹⁶。进度是诊断读出，模型的流采样坐标与实验规定时长继续各自使用原定义。[进度模块](../../../src/world/progress.py) · [数值证据](motif-results.json)

为新过程训练权重可以复用研究侧的 `prepare`、`learn`、`calibrate`。使用按基因列对齐的实际归一化 RNA，按独立生物单元划分训练、校准、留出。细胞头使用每细胞的 RNA，群体头使用匹配定义的群体均值。以训练过程中给定的阶段顺序提供 0.05–0.95 范围内的目标，记录所用过程、层级和表达单位。假设在该研究目录导入了训练模块：

```python
from clock_head import prepare, learn, calibrate

reference = prepare(train_rna, gene_names)
head = learn(reference, train_rna, train_stage, round_id=4)
head = calibrate(head, calibration_rna, calibration_stage)
head.w["level"] = "cell"  # use "population" for a head trained on population means
head.save("my-process.npz")
```

已拟合头可由 `ProgressHead.load(path, level=...)` 读取并在公开预测入口作为源 RNA 的只读诊断。运行独立过程时须重新检验阶段排序、校准和对真实下一状态的增益。[拟合程序](../../../multistep-intervention/2026-12-02-staged-world/tau/clock_head.py) · [原始阶段与未来对照](../../../multistep-intervention/2026-12-02-staged-world/tau/REPORT.md)

## 原生 Transformer 能否利用真正的同细胞 motif

用 DynaVelo 三份制备样本的 3,072 个细胞，固定其中一份拟合、一份开发、一份测试。256 个 RNA、128 个作者处理的 chromVAR motif 读出。开发集没有提供辅助标签，80 次更新后一次评估。两个种子各固定 102 个相同真配对索引，并比较同一组索引内错配或遮蔽全部辅助标签。三个模型均经过实际 `pretrain`、权重读回和 RNA-only 编码流程。组块只用于批处理，独立划分单位为制备样本。一次实测细胞只在一个划分内出现。

| 训练处理 | 原生辅助头的同期 RMSE，种子 7/29 | 用相同 102 真锚点在冻结状态上另拟合岭的平均 RMSE |
|---|---|---:|
| 102 个真锚点 | 0.97380 / 1.02945 | 0.86458 |
| 同样的锚点，细胞内对应打乱 | 1.20005 / 1.20354 | 0.92776 |
| 不公开配对标签 | 1.21094 / 1.21988 | 0.92760 |
| 同预算，完整 RNA 直接岭 | 0.77303 | — |
| 训练边际均值 | 1.17238 | — |

无标签臂的原生辅助头仅保留相同的随机初始化。辅助标签和掩码只在训练时进入目标损失，生成同一细胞预测时不读其 motif。真锚点两种子均改善生产读出，性能仍低于完整 RNA 直接岭。作者发布的 motif 经过 RNA 相关筛选和近邻平滑。该实验只验证同一时刻的测量预测，未增加独立制备样本数量，也没有测量细胞未来。研究继续允许 RNA 单独配置，默认不创建辅助读出参数。[实验代码](motif.py) · [预测与标签](motif-predictions.npz) · [既有小模型匹配对照](../../../multistep-intervention/2026-12-02-staged-world/pretrain/REPORT.md)

非配对 RNA、ATAC 的独立接收、错窗/错图、观测约束和未来实验见[非配对复验](UNPAIRED.md)。`python -B motif.py` 重训六个生产模型；`python -B verify.py` 从紧凑原始面板重新核对同期和多步分数。
