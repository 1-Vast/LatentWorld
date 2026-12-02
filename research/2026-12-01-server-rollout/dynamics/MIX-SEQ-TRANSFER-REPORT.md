# 发育状态斜率迁移到 MIX-Seq

在 7 种整药留出的 24 小时 RNA 预测上，冻结 Jerber 状态斜率的按药平均 RMSE 为 **0.28489**，目标训练药独立拟合斜率为 **0.25199**，零斜率为 **0.25496**。七个药物上，冻结权重的误差均高于另两臂。这个固定诊断涵盖八个精确匹配基因和一个源数据集。 [固定协议](MIX-SEQ-TRANSFER-PROTOCOL.md)

## 精确基因交集

逐个检查 MIX-Seq Expt10 的 9 个官方 `genes.tsv`。面板全部 64 个符号均唯一且对应同一个稳定 Ensembl ID。Cuomo 256 个坐标、Jerber 247 个坐标与 MIX-Seq 面板的精确交集相同，共 8 个基因。拟合源选 Jerber，因为它和 MIX-Seq 均使用 `log1p(CP10K)`。 [映射与原始来源指纹](mixseq_transfer_mapping.json) · [MIX-Seq RNA 面板准备记录](../evidence/mixseq-receipt.json)

| 基因符号 | Ensembl ID |
|---|---|
| ACTB | ENSG00000075624 |
| ACTG1 | ENSG00000184009 |
| GAPDH | ENSG00000111640 |
| B2M | ENSG00000166710 |
| JUNB | ENSG00000171223 |
| DUSP1 | ENSG00000120129 |
| MCL1 | ENSG00000143384 |
| VIM | ENSG00000026025 |

## 留出实测 RNA 读数

Jerber 源侧用 `pool10` 依赖分量的 143 条完整历史，从 D11→D30 和 D30→D52 拟合标准化状态至位移的 8×8 系数。MIX-Seq Expt10 有 594 条已核结构的药物 × 细胞系记录。每次留出整个药物，其余六个训练药提供 RNA 中心和尺度、化学条件标定与位移均值。三臂从同一细胞系的实测 24 小时 DMSO RNA 及相同的化合物结构编码启动。其中冻结臂直接使用 Jerber 数值系数，目标独立拟合臂用训练药重新拟合，零斜率臂只用条件位移均值。

| 留出药 | 记录 | 冻结 Jerber 斜率 | 目标独立拟合 | 零斜率 |
|---|---:|---:|---:|---:|
| Afatinib | 86 | 0.21849 | 0.17891 | 0.18160 |
| Everolimus | 77 | 0.23300 | 0.19418 | 0.19790 |
| Gemcitabine | 86 | 0.31247 | 0.28610 | 0.28964 |
| JQ1 | 87 | 0.31801 | 0.28359 | 0.28694 |
| Prexasertib | 82 | 0.32118 | 0.29914 | 0.30231 |
| Taselisib | 85 | 0.26347 | 0.22670 | 0.22845 |
| Trametinib | 91 | 0.32759 | 0.29530 | 0.29788 |
| 按药等权 | 594 | 0.28489 | **0.25199** | 0.25496 |

评估单元是整药。同一细胞系可出现在训练药和测试药中。目标起点是同期溶剂对照，响应是处理终点对同期对照的表达差。面板限于先前筛选出的匹配记录，七药范围沿用已核结构条件。检查中替换留出 RNA，全部预测逐元素一致。将 Jerber 系数置零后，逐元素复现零斜率臂。结果适用于这一组冻结系数、共享基因和终点评估。

## 复算

服务器与本地各药 RMSE 均在 `1e-14` 绝对容差内一致。归档的实测终点和对照 RNA 已逐元素核对至原始小面板。便携包与拟合脚本需要 Python 和 NumPy。 [便携输入](mixseq_transfer_panel.npz) · [准备脚本](prepare_mixseq_transfer.py) · [拟合和复算脚本](mixseq_transfer.py) · [服务器评分与系数](results/mixseq_transfer_scores.json) · [逐行预测](results/mixseq_transfer_predictions.npz)

```powershell
python -B mixseq_transfer.py --panel mixseq_transfer_panel.npz --out results
python -B mixseq_transfer.py --verify results/mixseq_transfer_scores.json
```
