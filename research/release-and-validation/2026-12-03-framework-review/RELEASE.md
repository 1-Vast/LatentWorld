# v4 核心评价与真实数据复核

本次发布为群体 RNA 转移和独立功能终点增加评价。实测证据支持保留起始状态、训练侧共同变化和实测中态重启作为比较条件。新的批次与培养孔偏差适配器保存在研究目录。

| 授权服务器复核 | 独立单位与问题 | 结果 |
|---|---|---|
| 全量测试 | 同一环境分别运行发布前与发布后测试 | 发布前 131 项通过，发布后 149 项通过。 |
| Jerber 自然发育 RNA | 300 条边构成 150 条两步轨迹，其中 7 个留出供体进行错配比较。同一冻结权重、同一输入重放发布前后结果 | 351 个既有数值完全一致。37 个首段及重启指标与独立算法最大差低于 5 × 10⁻⁸。本供体实测中态重启 RMSE 为 1.08336，错换供体为 1.08724。该面板没有不同第二动作。 |
| Howard 连续成像 | 3 块整板留出、72 个物理孔，按板、真实时长、处理臂分成 6 组 | 首段预测相对各组平均变化的孔间 R² 为 −0.01710。按发布实现重算与归档之差低于 3 × 10⁻¹⁶。 |
| Busch 克隆 RNA 与功能 | 8 个训练克隆、5 个留出克隆，每个有 20 个候选。比较 6 种方法 | 126 项功能指标及参照与独立评分的最大差低于 2 × 10⁻¹⁴。按部署可见的亲本和首段分组，当前完整菜单上的事后最低平均遗憾为 0.04462，冻结共同响应已达到该值；两次技术重复的最佳动作仅在 1/5 克隆上一致。 |
| Yang/Howard 首段偏差 | 3 块新评估板，4 项预设检验，长间隔板的两个时间窗共享 60 孔 | 从原始表复算 216 项首段变化和 27 项评分，差为零。替换留出标签后重新拟合，预测差为零。144 项探索性分解核对的最大差低于 7 × 10⁻¹⁶。仅 BT474 的增益点估计通过，其区间跨零。 |

Jerber 的 RMSE 使用训练侧标准化的表达，Howard 的 R² 以板内新增变化为目标，Busch 的遗憾使用功能读出。每项只在自身面板和评价覆盖内比较。Yang 的数据取自 Howard 等的实验，两者的归档不能视为独立实验室重复。

## 在服务器复核

发布工作目录为 `/root/autodl-tmp/lcw_core_release_20261203`，其中 `baseline` 和 `released` 分别为发布前后代码，`WORLD_PY` 指向已安装项目依赖的解释器。Jerber 复核需要先用同一权重、同一轨迹归档分别运行两版 `evaluate-rollout`，生成命令中的两份输入报告。原始矩阵、完整预测和权重位于授权服务器。

```bash
cd /root/autodl-tmp/lcw_core_release_20261203
(cd released && "$WORLD_PY" -m pytest -q)
"$WORLD_PY" verify_rollout_release.py --project "$PWD/released" --checkpoint ../lcw_etg20_20261203/scaling/base.pt --data ../lcw_etg20_20261203/scaling/edges.npz --before jerber-before.json --after jerber-after.json --out jerber-release.json
"$WORLD_PY" verify_plate_release.py --project "$PWD/released" --study ../lcw_culture30_20261203.n3DUWt --out howard-release.json
"$WORLD_PY" released/research/2026-12-03-framework-review/verify_decision_release.py --project "$PWD/released" --study ../lcw_midpoint_diagnosis100_20261203 --out busch-release.json
```

三个发布脚本分别复核 RNA、培养板和功能读出。新 30 轮研究的原始表复核与分量复核使用该研究的归档输入。[数值与指纹](release-verification.json) · [RNA 轨迹脚本](verify_rollout_release.py) · [培养板脚本](verify_plate_release.py) · [功能脚本](verify_decision_release.py) · [首段原始表复核](../../state-prediction/2026-12-03-origin30/audit.py) · [首段分量复核](../../state-prediction/2026-12-03-origin30/verify_components.py)

## 本次归档的研究

- [物理培养孔与实测中态重启](../../second-action-decisions/2026-12-03-culture30/REPORT.md)
- [世界模型数据流与功能评价](../../multistep-intervention/2026-12-03-follow50/REPORT.md)
- [Stage 2 状态依赖的响应](../../second-action-decisions/2026-12-03-stage2-core100/REPORT.md)
- [首段、克隆功能与同输入下界](../../midpoint-state/2026-12-03-midpoint-diagnosis100/REPORT.md)
- [首药前生长轨迹与跨批新增变化](../../state-prediction/2026-12-03-origin30/REPORT.md)

另用同一批留出群体比较了六种 RNA 预测，并按克隆核对了功能策略相对共同响应减少和增加的遗憾。[相同样本上的结果及复算入口](MATCHED-CHECKS.md)
