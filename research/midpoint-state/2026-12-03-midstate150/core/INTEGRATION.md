# 新预训练编码接入封存

正式检查点形成之前冻结。先用 pilot 验证维度、单位、分组隔离与输出，不据此更换冻结规则。使用 `initial-natural`、`rna-natural`、`paired-natural` 三份同架构检查点。每个功能折保持同一轴选择、留出线和原始 DMSO 到耐受的中态变化，只将预测首段及保留起点的 `opening` 换为冻结的新 RNA 表示。研究没有逐孔给药前单细胞 RNA；每条线只有一个 CCLE 亲本 bulk 参考。

CCLE 2019 官方分子谱标注 RNA Seq RPKM。各线从完整归档的亲本测量，按所有实测符号的线性 RPKM 总量缩放到一万，再取自然对数 `log1p`。检查点 1,024 个坐标按唯一、大小写完全一致的 HGNC 符号匹配；遇到歧义舍弃该坐标，缺失值用掩码表示。只应用预训练域的 μ/σ 和 ±8 截断，逐个 bulk 谱作为一个群体表达向量编码，再使用自然分化权重中已冻结的隐校准。单核计数与 bulk RPKM 同比例缩放后仍有测量偏差和群体异质性损失。[CCLE 官方分子谱类型](https://raw.githubusercontent.com/cBioPortal/datahub/master/public/ccle_broad_2019/meta_mrna_seq_rpkm.txt)

原始128基因沿用已有折内选择，还额外比较同样重排且标准化的匹配 RNA 坐标直接输入，即绕过编码器。三套隐表示以完全相同接口读入已经封存的 LARRY 75 轮混合权重，功能校准只取其他细胞系。轨迹归属固定到细胞系，评价按该来源等权。每种表示报告共同、跳过、错换、开环、实测重启和冻结的同预算直达。另给每种表示各自75个直接核岭候选在功能训练线内留一选择（五个特征保留比例、三个核和五个岭强度）；它拥有额外的目标域选择机会。记录实际调用的权重哈希、映射覆盖、留出置换和指标。

最小调用如下。每行是一项实际生物来源。若同一来源含多个细胞，须在与所用编码器一致的采样或聚合尺度上建立起点。最后一个维度分别是起点隐维、中态变化基因、动作响应坐标。复现实验的冻结多候选组合见 `pretrained.py`，下面示例展示单个候选的接口。

```python
from adapter import Fold

fold = Fold(opening_latents, measured_changes, observed_action_contrasts,
            repeated_changes, train_source_indices)
fit = fold.candidate(("joint", 32, 1.0, "quadratic"))
prediction = fold.predict(fit, new_opening_latents)
branch_prediction = prediction["open"]
first_leg_change = prediction["change"]
```
