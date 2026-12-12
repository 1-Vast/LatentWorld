# 四臂试验的计算与复现

[研究判断](POSITION_RESULTS.md) · [预先决定](POSITION_TRIAL.md) · [拟合前补充说明](POSITION_IMPLEMENTATION.md) · [独立验证条目](analysis/position-verification.md)

## 同步数和同处理器时间分开报告

每折训练 36 孔、测试 21 孔，五个参数互不共享的种子批量计算，固定 CPU 单线程、float64、320 次全批更新。计算量通过 [ATen 运算追踪](placement_profile.py)取出实际矩阵乘法和读出点积，按每项一次乘加记。不含损失、激活、加法、优化器。训练秒数含优化器，汇总三折五种子一起运行的进程时间。保存字节数是训练单次前后向所需的去重存储，双网络取最大成员。首轮整体进程峰值 375,940 KiB，各模型共享运行时，不据此比较单模型峰值。

| 模型 | 每种子参数 | 单折单步前后向乘加 | 保存字节 | 三折训练秒 | 单臂毫秒 | 四臂共享毫秒 | 四臂分开毫秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T | 39 | 198,720 | 232,328 | 1.742 | .405 | 1.268 | 1.550 |
| O | 40 | 202,320 | 203,568 | 1.618 | .372 | 1.217 | 2.009 |
| S | 39 | 198,720 | 232,328 | 1.665 | .722 | 2.339 | 1.570 |
| D+ | 40 | 144,000 | 98,448 | .405 | .041 | .143 | .141 |
| DΣ | 40 | 144,000 | 98,448 | .428 | .059 | .268 | .224 |
| F | 40 | 173,160 | 173,968 | 2.020 | .430 | 1.396 | 1.670 |
| DD | 40 | 144,000 | 69,568 | .794 | .088 | .295 | .384 |

推理时间按第一折 21 个起点与全部种子，重复 40 次取均值，排除日程准备、文件读写和打分。直接法只算终点。DΣ 共享为额外编译诊断，正式推理计算四份十项和。T 的共用两步将四臂 163,800 次线性乘加降到 139,230 次。D+ 直接读取四个终点计划只用 16,800 次。T 的复跑四臂共享与分开耗时 1.284 与 1.561 毫秒，D+ 的共享接口为 .146 毫秒。单次测时受调度影响，S 首轮共享耗时尤其不稳定。[两次资源记录](evidence/placement_runtime.csv) · [汇总器](position_timing.py)

各训练折每四步保存一次权重。先依据首轮进程耗时落盘[两个预算](evidence/position_budget.json)，才开启评分。以符合条件的网络达到 320 步的最短总时间作为上限，检查点不得越过预算，复跑沿用首轮步数。短档上限 .1854 秒，最大未用 .0186 秒以内。长档 .3708 秒，未用 .0159 秒以内。数值是不同步数下的同硬件资源诊断，预算仅覆盖网络类对照。岭回归是单独的闭式简单基线。

| 方法 | 短档步数 | 短档主 RMSE | 长档步数 | 长档主 RMSE | 320 步主 RMSE |
|---|---:|---:|---:|---:|---:|
| T | 20 | .9733 | 56 | .7584 | .4640 |
| O | 36 | .9299 | 72 | .6597 | .4209 |
| D+ | 144 | .5219 | 292 | .4436 | .4427 |
| DΣ | 136 | .6395 | 276 | .5899 | .5947 |

[全部预算结果](evidence/position_compute.csv)。等步数的 T 与 O 用相近计算。T 对 D+ 的计算成本明显更高，等时后仍未通过。不能把步数相同当成等计算获胜。

## 数据、模型与回执

服务器实验根目录为 `/root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV`，独立重跑在其下的 `replay`。完整训练输入、全部预测张量、每次复原的切点与权重只存在服务器。源数据由 [Ram 等](https://doi.org/10.6084/m9.figshare.27047617.v1)发布，原表读取器为[已核对的版本](../../multistep-intervention/2026-12-10-ekar-branch/prepare.py)。

| 时点 | 已固定项目 |
|---|---|
| 新模型比较前 | [三份原始设计及证据摘要](evidence/position_before.sha256)，分配、缺失和历史证据单独[复核](evidence/position_reproduction.json) |
| 拟合前 | [输入角色](evidence/position_inputs.json)、[合成运行](evidence/position_smoke.json)、[独立 NumPy 规则核对](evidence/placement_law.json)、[模型与评分代码](evidence/position_lock.sha256) |
| 盲推完成 | [移除未来文件、改写分组和删除后续读数](evidence/position_blind_check.json)时全部四个配置输出文件相同。独立运行也检查单支、重排、干扰支、共用切点和五种子独立梯度。实测重启另存 |
| 评分前 | [补充检验、CPU 时间档和预测封存摘要](evidence/position_prescore.sha256)，评分后与[原始主表摘要](evidence/position_prepatch.sha256)比对 |
| 完成 | [第二套评分核对](evidence/position_recheck.json)共 47,573 项，最大绝对偏差不超过 4.45e−16。[390 文件逐字节一致](evidence/placementstudy_reproduction.json)，共 36,389,386 字节。[逐文件散列](evidence/placementstudy_artifacts.sha256)含输入、模型、预测、切点、逐组指标与代码。耗时不作字节一致承诺 |

两次运行读取相同的发布观测。独立环境重算验证可复现性，不增加独立生物样本数。

## 评分后的修正

1. 第一次主表和板位诊断完成后，计算预算表的写出函数收到了字符串路径，导致中断。只把参数转为 Path，未改评分算法、模型、步数或预测。[原程序](analysis/position-lock/placement_trial.py#L62) · [修正](placement_trial.py#L62) · [两种程序摘要](evidence/position_io.sha256)。首次成功写出的所有表在再次评分后摘要相同。
2. [独立核验原稿](analysis/position-lock/placement_recheck.py)把固定策略表的比例当计数。修订[独立核验器](placement_recheck.py)使字段定义一致。另以已逐项核过的种子值复核严格大于号。仅整状态全置换这个代数恒等对照在不同求和顺序下，约 2.23e−16 以内的误差能改变严格胜负计数，已列入 strict_win_roundoff。该对照按平局解释。主评分表及预设门槛未变。
3. 复核拟合前、评分前清单时分别将 placement_trial.py 与 placement_recheck.py 指向 analysis/position-lock 下的对应原稿。验证最终文件时用 390 文件清单。

## 在隔离副本中复算

以下使用服务器工作环境，代码和输入只读复制到新的空运行目录。跳过已有运行目录，保留先前权重。以原始 `env.sh`、`sources.py`、`placement_*.py` 和 `menu_source/prepare.py` 为依赖，建立空的 log、evidence 和 studies 目录。在新运行目录中执行下列顺序。继承原先计时档进行逐字节核对，另行测量可在盲推之前用 placement_fit.py budget 生成新档并单独命名该运行。

```bash
source env.sh
panel="$D/lcw_branch_predictive_flow_20261211/ekar_source/panel"
archive="/root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV"
"$P" -B placement_menu.py menu_source "$panel/df_tx_MCF10A.xlsx"
"$P" -B placement_coverage.py menu_source "$panel"
"$P" -B placement_assemble.py menu_source "$panel"
"$P" -B placement_trial.py smoke
"$P" -B placement_fit.py main one_a one_b boundary
cp "$archive/evidence/position_budget.json" evidence/position_budget.json
"$P" -B placement_forecast.py blind main one_a one_b boundary
"$P" -B placement_trial.py cost
"$P" -B placement_blind_check.py blind
"$P" -B placement_private.py blind
"$P" -B placement_forecast.py observed main one_a one_b boundary
"$P" -B placement_profile.py
"$P" -B placement_trial.py score
"$P" -B placement_private.py score
"$P" -B placement_blind_check.py imbalance
"$P" -B placement_recheck.py
```

[历史语料选优审计](position_archive.py)另依赖六个 scale_fits 档案。仅在原历史档案可得时运行。两个计算目录都完成后，position_timing.py 汇总资源消耗。
