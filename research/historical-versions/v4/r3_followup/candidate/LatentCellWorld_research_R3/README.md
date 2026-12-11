# LatentCellWorld：R3 机制研究包

日期：2026-11-30。目标是检验**状态依赖的共享响应机制是否具有独立预测作用和跨条件复用能力**。

## 当前状态

新候选保留在 research/lcw_research，未晋升到默认 src。完成的是本轮数值测试、上传 R2 CSV 的独立复算、四种合成机制场景，以及 NPZ→拟合→验证选择→测试预测的闭环 smoke。没有重新训练原 v5，也没有新增真实数据疗效结论。

配套核心包提供 lcw_mechanism。两个 ZIP 解压到同一父目录即可运行；也可先 pip 安装 core。依赖 NumPy、SciPy，无 GPU 或 Torch 要求。

## 直接运行

~~~bash
# 数学性质与数据/评估约束测试
python LatentCellWorld_research_R3/validate.py

# 四类合成场景 × 三个种子；选择一个尚不存在的输出目录
python LatentCellWorld_research_R3/run.py synthetic --out runs/synthetic

# 产生一份明确标为 synthetic 的接口档案
python LatentCellWorld_research_R3/run.py synthetic --make-smoke-archive --out runs/input

# 完整 summary-archive 验证链
python LatentCellWorld_research_R3/run.py archive \
  --archive runs/input/smoke.npz --manifest runs/input/smoke.json --out runs/archive

# 有限支持倾斜、带权分布指标、OT 数值闭环
python LatentCellWorld_research_R3/run.py distribution-demo --out runs/distribution.json

# 独立复算上传 R2 表格
python LatentCellWorld_research_R3/run.py audit \
  --csv LatentCellWorld_research_R3/research/evidence/R2_BASELINE_COMPARISON.csv \
  --report LatentCellWorld_research_R3/research/evidence/R2_USER_REPORT.md \
  --output runs/R2_recalculation.json
~~~

输出路径存在时训练 runner 拒绝覆盖；新实验使用新的目录。现有 results 是随包的已执行证据，不应作为新运行输出路径。

## 实现清单

| 模块 | 已实现内容 | 没有据此声称的能力 |
|---|---|---|
| susceptibility.py | 固定 action 特征、源协方差、可选真实边 cross-moment；共享算子凸拟合；refit/frozen/tethered/zero；结构破坏 | 真实生物因果图、普适静态→干预转移 |
| tilt.py | 精确经验分布指数倾斜、广义力/协方差导数、ESS、凸包与最小族检查、Gaussian 归一化条件 | 有限支持外的新细胞；利用测试目标反推 field 的预测 |
| baselines.py | action、均值/二阶矩 Ridge；严格参考对比的 RBF KRR | 神经大模型 SOTA 或机制专属优势 |
| archive.py / export_adapter.py | 实际源/目标群体的 summary 档案与回调导出；哈希、面板和共享样本检查 | 直接读取本轮未附的 H5AD 或原 v5 内部 API |
| run_archive.py | train/validation/test 固定，匹配读出，逐独立单位评分，raw/非负投影双口径 | 原始 cell distribution 完整训练；自动科学晋升 |
| transport.py | 对数域 balanced Sinkhorn、边缘误差与失败处理 | 真实单细胞配对、未知死亡/增殖、OT 空间图 |
| synthetic.py | 正例、action-only 零机制、常协方差不可识别、测试机制改变反例 | 对独立真实数据的外推结论 |
| summarize_evidence.py | 上传 2,897 行 CSV 的内部一致性复算 | 原训练/原预测矩阵/缺失逐供体回执的重现 |

## 两个研究对象

1. **固定坐标上的条件易感性响应。** 变化的是源状态统计，跨条件共享的是 action→响应 field 算子。其作用需通过同输入强基线及机制破坏对照验证。
2. **可识别性与机制证据协议。** 数学上检查 nuisance 投影后的秩；实验上分别检验独立作用、跨背景复用、未见 action。数值满秩不等于生物因果，预测领先不等于参数唯一。

它们是研究假设与验证工具，尚未构成已确立的两项论文创新。

## 文档入口

- research/docs/R3_RESEARCH_PROTOCOL.md：总体数学、分阶段任务、指标、终止与同步条件。
- research/docs/CELCOMEN_MATH_REVIEW.md：原论文核验、推导和不能直接迁移的保证。
- research/docs/DATA_ADMISSION.md：现有各数据集能验证什么、缺什么。
- research/docs/ARCHIVE_FORMAT.md：真实数据导出与接口契约。
- research/docs/METRICS_AND_OT.md：估计器、带权口径与 OT 边界。
- research/evidence/R2_AUDIT.md：上传实验证据的独立审计。
- VALIDATION.md：本轮实际运行结果、失败场景与未完成事项。
