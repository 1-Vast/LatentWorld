# 用真实细胞位置检验三角形平均宽度

**真实组织中的三点平均宽度可以精确计算，但本次没有改善任何一张留出切片的静态表达预测。** 以一个中心细胞和两个最近邻细胞的质心构造三角形，在两条中心到邻居的距离和局部密度之外再加入半周长，三张切片等权 RMSE 从 **0.911912** 变为 **0.911982**。错配几何得到 **0.911974**。这些微小差值保留到六位以展示方向。[冻结协议](PROTOCOL.md) · [逐切片结果](scores.json)

三张组织切片来自两块载玻片。健康和胶质母细胞瘤切片在同一载玻片，阿尔茨海默病切片在另一块，两块的附加探针面板也有差别。统计留出单位为组织切片，切片差不能单独归因于疾病或生物个体。[10x 取材与载玻片布局](https://www.10xgenomics.com/datasets/xenium-human-brain-preview-data-1-standard)

| 每张整片留出的 52 基因 RMSE | Alzheimer’s | Glioblastoma | Healthy | 三切片等权 |
|---|---:|---:|---:|---:|
| 自身可见 RNA 与深度 | 0.838304 | 0.953247 | 0.942875 | **0.911475** |
| 自身＋两条径向距离与局部密度 | 0.839087 | 0.953948 | **0.942700** | 0.911912 |
| 再加一项径向特征 \(d_2/r_8\) | 0.841117 | 0.954411 | 0.942761 | 0.912763 |
| 再加邻居间第三边 \(e\) | 0.839151 | 0.954029 | 0.942766 | 0.911982 |
| 再加三角形半周长 \(W\) | 0.839151 | 0.954029 | 0.942766 | 0.911982 |
| 再加错配的第三边 | 0.839123 | 0.954095 | 0.942703 | 0.911974 |

从 110,248 个实测细胞的原始质心中建立各切片自己的邻接关系，每切片取 4,000 个中心。264 个面板基因中预先遮蔽 52 个，相邻细胞只提供位置。输入深度和归一化分母由中心的 212 个可见基因计算。物理距离使用微米，H5AD 的 \(x,y\) 与原始质心字段逐细胞相同。三张切片的三点宽度中位数依次是 **33.98、32.18、36.71 µm**。位置并非由模型隐轴定义，两张训练切片决定所有回归系数和特征尺度。[10x 官方数据](https://www.10xgenomics.com/datasets/xenium-human-brain-preview-data-1-standard) · [SpatialCorpus 固定数据文件](https://huggingface.co/datasets/theislab/SpatialCorpus-110M/blob/591daebe485b7ad9b1c86efb73bfcd7aa43667ae/10xgenomics_xenium_human_brain.h5ad) · [10x 质心单位](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/2.0/analysis/xoa-output-understanding-outputs)

对真实三点，OpenAI 论文定义的归一化平均宽度为 \(W=(d_1+d_2+e)/2\)。设 \(P\) 为训练折两条径向距离、密度及截距的投影，则训练残差 \((I-P)W=(I-P)e/2\)，留出折使用对应的训练系数也有同样关系。将两项分别标准化后最大差为 \(5.33\times10^{-14}\)，因此表中两个模型有相同预测。若三条边已经完整可见，向线性设计增加半周长不会增加其列空间维数。错配对照在同一切片内按第二、八近邻距离分层，向另一中心借用夹角，再以原来的两条边构成有效三角形。[OpenAI 原文与证明](https://github.com/openai/math/blob/92b516ef8e2abf66c3db7aa31438d3010bc7956f/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex) · [拟合代码](triangle.py)

独立使用 BallTree 在源文件重建 12,000 个质心的 24,000 条近邻边，与冻结索引逐一相符。从物理坐标重算的边长与宽度最大差为零，72,000 条中心×模型的平方误差和重新汇总到 18 个模型×切片分数，最大差为 \(2.0\times10^{-15}\)。三张切片各自的供体与病理绑定，实验只观测同期 RNA 和物理距离。测量空间传播、动作响应或组织机制还需要有对应关系的时间或干预终点。[归档数组](held.npz) · [核验代码](verify.py) · [核验回执](verification.json)

从项目根目录复算。

~~~powershell
python -B research/v5/2026-12-03-tensor20/spatial/triangle.py datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad
python -B research/v5/2026-12-03-tensor20/spatial/verify.py datatset/SpatialCorpus-110M/10xgenomics_xenium_human_brain.h5ad
~~~
