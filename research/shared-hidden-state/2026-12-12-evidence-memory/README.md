# 共享隐空间的职责与去留

**当前结论是保持可替换的测量表征、共同前史接口和实测重启。对已知计划先用直接预测。** 现有数据可检验部分群体预测。保留预测中态、用它比较后续动作以及据此推荐方案，各自需要增量证据。

[先读架构判断总表](REPORT.md)　·　[四篇 2026 论文能借什么](FOUR_PAPERS.md)　·　[主分支试验](POSITION_RESULTS.md)　·　[方向约束的真实检验](BRANCH_RESULTS.md)

## 按问题查阅

| 需要回答的问题 | 首选入口 | 深入核验 |
|---|---|---|
| 旧图中四个“共享”到底实现了哪些 | [职责审计](POSITION.md) | [实际训练与模型出处](analysis/release-path.md) · [测量和转移](analysis/measurement-summary.md) · [勘误](POSITION_NOTES.md) |
| 按基因学历史权重的优势来自哪里 | [同预算、等权和等价公式](analysis/core-summary.md) | [半权重条件](analysis/half-mechanism.md) · [展开的数值核验](evidence/half_new_clock_checks.json) |
| 同一预测中态是否改变选择 | [MCF10A 共同前史、四个后续日程](POSITION_RESULTS.md) | [实验前判据](POSITION_TRIAL.md) · [切点交换细节](POSITION_NOTES.md) · [每次选择](evidence/position_choices.csv) |
| 方向是时间线索还是共用起点的结果 | [DynaVelo 与 FeatureMAP 的迁移](DIRECTION_RESULTS.md) | [错配与中心](DIRECTION_CHECKS.md) · [实际后缀方向](BRANCH_RESULTS.md) |
| 没保留生物差异，还是输出头读不出来 | [冻结表示更换读出](READOUT_RESULTS.md) | [不同后代与固定命运检验](MEASUREMENT_CHECKS.md) · [实测切点及同支持直达](CUT_VALUE.md) |
| 哪些功能读出有实测依据 | [筛选、组合、顺序和撤除](analysis/function-summary.md) | [47 组冻结记忆清除](evidence/placement_decisions.csv) · [三段识别反例](gram_check.py#L127) |
| 什么情况下值得升级、重训或采新数据 | [结论与门槛](REPORT.md) | [主张的证据界限](evidence/audit.md) · [时序记录](log/iterations.md) |

## 执行与复核

[环境、源码与档案](RUN.md) · [四臂复现](POSITION_RUN.md) · [方向复现](DIRECTION_RUN.md) · [GitHub 发布清单](evidence/github.sha256)

研究脚本以本目录为运行根，在授权远程服务器处理训练、推理、权重和完整预测。各命名任务重用同一字母时，请按所在试验的表头理解。跨试验的 RMSE、MSE、排序及遗憾都有不同定义，不能相加。

服务器归档的完整校验清单见 RUN.md。部分历史链接指向原工作区或服务器归档。
