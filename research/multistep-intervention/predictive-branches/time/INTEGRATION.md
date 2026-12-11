# 起点后验如何进入现有时间转移

真实时长由预约日程提供。起点阶段已知时，阶段索引选中同一训练日程上的一条路径。起点未知时，`StageClock` 先枚举符合预约时长的日程，用起点 RNA 对可行阶段加权，每条路径从起点各自编码，并用原主干逐段推进。各候选始终保留自己的状态，读取表达时才按概率求均值。只有一条可行日程时，起点概率为 1。缺少可行日程时接口返回错误。该条件概率用于拟合协议内的候选相对权重，区间校准与跨实验迁移另有数据要求。

## 现有入口

| 查询或资料 | 使用的入口 | 返回值 |
|---|---|---|
| 现有核心的动作和真实时差，起点小时已知或无共同绝对起点 | `LatentWorld.initial_state(source)` 和 `LatentWorld.rollout(..., elapsed_hours=..., events=...)`。若知道实测起点，在 `source` 中传 `source_time_hours` | 原动作条件下的开环状态。只在确有来源时传入绝对小时 |
| 同一培养条件有训练时点，待查询起点可能有多个阶段 | `StageClock.fit` 或 `fit_snapshots`，再调用 `CompactPopulationPredictor.predict_with_clock` | 各候选的起止阶段、权重、逐请求时点的潜状态和 RNA。调用 `mean()` 可读加权表达 |
| 同一条件有物理参照，查询需要任意非负小时或混合已知与未知起始日期 | 现有 `PhysicalTimeTransition.initial_state` 和 `rollout` | 延续同一拟合参照内的连续状态与物理时间。该方法的插值和支持范围由原模型定义 |
| 只有静态快照，缺少可用的排序或方向 | 现有 `LatentWorld.population_state(source)`，用 eval 模式的已校准编码器 | 当前 RNA 的表示坐标。坐标自身没有方向或小时单位 |

已有的 `ProgressHead` 继续输出相对进度的均值和方差。仅有相对进度时，使用已经独立建立的日期对应或配对时差才能进一步解释小时。新入口要求将拟合时相同的 RNA 表达单位、基因顺序和条件标识传给查询。

```python
from src.world.physical_time import StageClock

clock = StageClock.fit(
    train_rna,
    observation_hours=[0, 24, 48, 72],
    feature_names=model.features,
    condition_id="culture_a",
)
first = model.predict_with_clock(
    source_rna, [24], clock=clock, condition_id="culture_a"
)
second = model.continue_with_clock(first, [24], clock=clock)
rna = second.mean()
```

完整历史的 `train_rna` 形状为 `[训练群体, 日期, 基因]`。独立群体或不齐整的历史可调用 `StageClock.fit_snapshots(rna, observation_hours, ...)`，每一行单独对应一个小时标签，缺失标签填 `NaN`。阶段参考、基因尺度和距离温度只使用有日期的训练行，要求至少两个不同日期。可以用 `clock.times` 与 `clock.anchor_counts` 查看各日期锚定的行数，用 `clock.unanchored_count` 查看跳过的无日期行数。只观察到某些日期时，阶段只对应这些已知日期。已拟合的阶段特异读出必须和该日期列表对齐。

`source_rna` 只含查询的当前表达。结果包含 `expression[群体, 候选起点, 请求时点, 基因]`、`probability[群体, 候选起点]`、分候选的编码起点 `origin_states`，以及各次请求的状态序列 `states`。传 `start_stage=0` 可使用已知起点。跨过中间实测日程点时按实测间隔逐段前进，例如从 0 请求 48 小时先走两个 24 小时的转移。现有 `CompactPopulationPredictor.predict` 仍提供从已知阶段按传入时长直接前进的原有路径。

续推从上一次调用的最后状态出发，只返回新请求时点。接口保留仍符合日程的起点和各自状态，并用原始起点证据重新归一化，不读取起点 RNA。相同转移及相同完整日程下，两次调用的最终读出等于一次调用对应的最终读出。第一次返回的均值可以使用更大的候选集合。续推需要原拟合时钟，有可达的观测日期才能前进。使用底层 `clock.continue_rollout(previous, elapsed_hours, step=..., decode=...)` 时，调用方可通过 `step` 闭包供应下一动作；该接口验证状态可以传递，动作效果需要相应实测证据。

## 验证

在项目根运行针对时钟和相对进度的测试。

```text
python -B -m pytest -q tests/test_physical_time.py tests/test_progress_modality.py
```

在训练归档所在服务器，从已同步新代码的项目根运行真实 Transformer 回放。它载入冻结权重，使用当前版本的 StageClock 调用原始 `start → step → output`，验证起点候选数量、起点识别率、各预测方式的总体及分组 RMSE。旧结果中 Cuomo 的起点后验、等权日程与已知阶段分别是 0.12503、0.15226、0.12460。Jerber 的每个预约时长都只有一个候选，方法之间仅有数值精度差。新脚本要求各值与旧归档的绝对差不超过 `2e-7`。

```bash
python -B research/multistep-intervention/predictive-branches/time/replay_native.py \
  --panels /root/autodl-tmp/lcw_three_tests_20261202a/development-panels.npz \
  --architecture /root/autodl-tmp/lcw_three_tests_20261202a/project/research/2026-12-02-core-integration/architecture \
  --reference research/time-and-duration/2026-12-02-time-adapter/challenges.json \
  --out /root/autodl-tmp/lcw_three_tests_20261202a/time-integration-replay.json
```

服务器已用 Cuomo 和 Jerber 的原始面板及冻结权重回放整合入口。与旧归档相比，两队列全部比较字段的最大绝对差为 `1.49e-8`。旧时间报告随本轮研究发布。[本次服务器回执](native.json) · [旧报告](../../../time-and-dynamics/2026-12-02-time-adapter/REPORT.md) · [原分组数值](../../../time-and-dynamics/2026-12-02-time-adapter/challenges.json)
