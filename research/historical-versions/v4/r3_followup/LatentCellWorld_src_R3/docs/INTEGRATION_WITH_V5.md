# 与原 v5 的接入契约

本轮没有原仓库字节，不能可靠生成行级补丁、沿用未知 checkpoint layout 或修复原 Archive。新增命名空间 lcw_mechanism 避免与原项目的 world / drug 目录冲突。

## 编码器保持为可替换的冻结函数

研究包 export_adapter.export_unpaired_population_summaries 接受 encode([N,G])→[N,K] 回调。回调可连接 v5、SE、PCA 或固定程序，但必须由真实调用方保证：

- 训练模式关闭；Dropout、BatchNorm、EMA、gene ordering、mask 和归一化规则固定。
- 目标细胞可被编码以形成训练目标或离线评估，但不能作为 predict 的输入。
- 同一表示的机制头、Ridge/KRR、删除与随机对照使用同一回调、同一 checkpoint 和同一 RNA 读出。
- 推理参数与输入使用同一个 coordinate_id、action_schema_id、feature_mask_sha256。维数相同不能替代语义一致。
- 若使用 Torch，encode 的 device、dtype、no_grad/detach 由原工程适配层处理；本包为冻结表示的 NumPy 研究实现，不提供未经运行的 Torch 训练路径。

## 哪些结果可立即复用

数值 API 可用于现有工程的评价、数据审计和研究脚本。替换原模型默认 forward、重新解释旧模型 H、或者改变现有 flow 输出口径，都需要真实源码和原回归测试。新增检查不代表原文件已经修复。

程序坐标在缺失面板变化时会改变；ProgramProjector.transform 返回实际 mask 对应的 coordinate_id。逐细胞 mask 不同会返回 coordinate_comparable=False、coordinate_id=None，避免把不同 measured-subset 坐标混成一个机制数据集。其余任务仍可以使用这些数值作掩码重建输入，但不能无校正地用于跨群体 H 的解释。

## Readout ladder

必须保存五条路径，同一 train/validation/test、相同输出基因面板：

| 路径 | 用途 |
|---|---|
| RNA mean→Ridge/KRR→RNA endpoint mean | 信息量与预测强基线 |
| frozen latent→同类 Ridge/KRR→RNA endpoint mean | 预测信息是否可读出 |
| frozen latent→目标 latent→原 Decoder | 目标和 Decoder 额外瓶颈 |
| 真实目标逐细胞编码/解码后平均 | 域适配和重建路径诊断 |
| 真实目标潜均值经 Decoder | 非线性聚合诊断 |

后两条都是 oracle，不是理论误差下界，也不参与测试后的模型选择。真实中心加真实残差重新组合出原 latent cloud，应作为恒等性检查而不是独立性能臂。

R2 的 Parse oracle≈0.428 与原 Predictor≈0.428 说明编码/解码路径已包含很大的域误差。直接加入更复杂转移头不能保证消除这部分误差。可先用训练数据拟合直接 RNA 读出，再在相同读出下比较机制；不能用测试目标重校准 Decoder。

## 可逆同步

promotion.py 绑定候选源码摘要、数据划分、训练数据、预处理和协议摘要。staging 忽略 Python 编译缓存，仅复制已核验候选的常规文件到新目录。

本次科学候选状态为 experimental，不进入 core 默认路径。源接口适配和原 v5 回归未完成，所以不提供会覆盖已有 src 的自动命令。后续具备原源码及真实实验证据后，可以针对实际项目生成并测试补丁；不存在需要额外重构整个 Transformer 的先决条件。
