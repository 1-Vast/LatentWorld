# LatentWorld v4.1.1

**LatentWorld 是面向干预预测的动作条件群体世界模型。** 给定起点观测集合和一串带时长的动作，共享转移器逐段推进群体隐状态。已验证的核心创新是**保持单体边际的联合生成**。它以固定的单体预测概率为约束，用训练家系学习同源个体未来结果之间的依赖。由此可以生成一整组相关结果，也可以在观察其中一部分后更新其余个体的预测。[计算框架、架构图与算法](docs/MODEL.md)

多段干预用 `rollout` 承接预测中态。固定终点生成使用 `predict` 或 `spatial`。单段的 `screen` 在相同起点、背景和时间条件内按转录目标排序。依靠预测中态为陌生培养选出更好的第二药，仍待独立功能实验验证。软件版本为 4.1.1，权重格式为 `lcwm.world.v5`。[查询与候选比较](docs/DATA_CONTRACT.md#8-query-archive-与候选比较)

## v4.1 决策验收

共享转移既用于固定终点，也用于按实际时长和处理事件连续推演。群体 RNA 统一按有效细胞逐一解码后取均值；`evaluate-rollout` 在实测 RNA 空间同时检查最近一段和起点至当前的变化方向、幅度与误差。功能评价沿用 `lcwm evaluate-decisions`，可检验同首段后两个群体是否分别选对各自的第二动作，并度量完整菜单上最差五分之一选择的损失。[实测 RNA 评价](docs/DATA_CONTRACT.md#在实测-rna-空间检查每一步) · [成对决策与风险评价](docs/DECISION_EVALUATION.md#repeat-supported-reversals-and-tail-loss)

在 CHLA-9 两个已知有分歧的阶段，提供另一培养的两药补测后，实测中态降低了固定剂量菜单的平均损失。扩大到六个阶段、关闭补测时，起点直接岭领先。预测中态尚未在独立培养上稳定保住第二动作的选择收益。研究模型、相同预算对照、剂量菜单与发布验证可从[本版资料入口](research/2026-12-04-stage2-release/README.md)查阅。

### 有谱系观测时生成同一克隆的多个后代

`CloneFateReference` 在训练克隆中估计后代命运的共现结构。对新克隆，输入在相同培养方案和时间窗下预测的单后代命运概率，即可生成多个相关后代或计算两后代的联合概率。观测前，每种命运的边际概率与上游预测一致。若同一克隆已有部分后代在同一终态窗被实测，`observe` 用这些计数更新其余后代的预测。每个已测后代计入一次，各批观测须使用相同的终态类别顺序。[独立培养及原生模型验证](https://github.com/1-Vast/LatentWorld/blob/research/research/2026-12-04-core-confirm/REPORT.md) · [4.1.1 服务器复核](research/2026-12-05-framework-convergence/verification.json)

```python
import numpy as np
from src.world import CloneFateReference

reference = CloneFateReference.fit(training_clone_fate_counts)
state = reference.condition(predicted_fate_probabilities)
joint = state.pair()
simulated_counts = state.sample_counts(descendants=8, draws=1000, rng=np.random.default_rng(7))
remaining_fate_probabilities = state.observe(observed_sister_counts).marginal()
```

## 代码结构

- [世界模型](src/world) 编码起点和动作，通过共享转移推进到群体隐状态 $S_t$。轨迹组批与拟合由同一模块管理。
- [下游任务](src/tasks) 将隐状态解码成未来 RNA、评价单步和多步结果、生成同源后代的联合命运，并执行候选药物排序与功能评价。

`main.py` 的命令和参数沿用原版。直接导入历史模块的脚本需要更新路径，或使用相应的归档提交复现。

## 训练与验证入口

Stage 1A 使用单个 RNA 编码器，用实测表达监督重建和被遮盖的基因组。Stage 1B 冻结表征，在真实有先后关系的群体快照上训练共享转移。历史 EMA 教师检查点可从原入口载入，活跃参数仍按原模型严格校验。

`fit-transition --path-batching group` 默认按轨迹长度和首段语义组批。冻结编码器、使用 FP32 且细胞预算覆盖整批时，可选 `--path-batching cache` 复用起点编码和终态监督；随机抽取细胞或使用混合精度时，训练使用逐条计算。可显式指定 `--path-batching serial` 复现逐条对照。

`evaluate-rollout` 的 `skip_first_specific` 用相同首段条件下训练群体的平均预测隐位移替换第一段个体更新，保留本群体的起点、实验时钟和后续动作。用 `skip_first_matched_open` 在相同覆盖上比较普通开环。`shrunk_common` 用训练群体的实测分支差估计共同响应，在独立开发数据上选择收缩系数后评分。报告同时给出系数、校准样本数和可比较的留出分支数。

首段验收使用训练培养的实测平均变化作共同参考，单独评估当前群体新增的偏差。提供物理板和处理臂时，可查看板内预测 R²。到第二段，`evaluate-rollout` 用同一读出比较本群体和错配群体的实测中态，同时给出能共同评分的开环、直达与跳过首段更新结果。[轨迹评价数据格式](docs/DATA_CONTRACT.md)

`lcwm evaluate-decisions` 用留出培养或克隆的实测功能终点评分，分别报告响应差、两动作选择损失、完整菜单选择损失与技术重复一致性。新留出培养板上的首段特异变化仍未稳定优于共同响应，按起点预测的中态选择第二动作仍待验证。[功能评价命令](docs/DECISION_EVALUATION.md) · [真实数据复核](https://github.com/1-Vast/LatentWorld/blob/60210830b293a8bc54fd07854b910618958ad8a2/research/2026-12-03-framework-review/RELEASE.md)

`evaluate-rollout` 在实测分支差上另给出训练组几何中位数参照（`train_geometric_median`），按独立训练组等权，并报告覆盖当前基因面板的组数。44 个留出姐妹克隆上，三十轮研究原型开环 RMSE 为 0.70125，几何中位数为 0.69987。当所有克隆都进入相同中态时，错换首段增量也能使误差上升，判断群体特异响应还要对照完整中态和同信息直达预测。[三十轮结果与可运行样例](https://github.com/1-Vast/LatentWorld/blob/research/research/2026-12-02-world30/REPORT.md)

## 时间、状态与干预

| 核心模块 | 输入、输出与证据范围 |
|---|---|
| 群体状态初始化 | `GeneEncoder` 和 `LatentWorld.initial_state` 从起点的细胞 × 基因 RNA 矩阵保留各有效细胞的隐状态。可直接指定起始小时。阶段缺失时，`StageClock` 可用同一过程的训练参照估计多个候选起点，`rollout --progress-head` 可附加起点进度读数。 |
| 可承接下一动作的共享转移 | `ProgramAnchoredTransition` 经 `LatentWorld.step` 接收当前状态、动作及参照、处理事件和实际时长。`rollout` 从预测中态继续开环推演。实测重启则在下一段前读取新观测的群体 RNA。 |

相同亲本 RNA 和相同首段协议只能支持对这组克隆共同作出的预测。若要判断中态能否帮助选药，应在相同留出群体上分别比较终点 RNA、动作差以及选错动作的实测损失。[状态与转移实现](src/world/model.py) · [实验时钟](src/world/physical_time.py) · [同样本比较与服务器复核](https://github.com/1-Vast/LatentWorld/blob/5405bb55b30f88d6cf582af9262a734ddf66a1a9/research/2026-12-03-framework-review/MATCHED-CHECKS.md)

Stage 1 先用 `pretrain` 学习 RNA 表示，再用 `fit-transition` 从实测先后快照学习自然转移。Stage 2 用 `fit` 学单药响应，再用 `fit-transition` 和真实多段路径校准同一转移。开环推演从第一段的预测状态执行第二段动作。对应数据格式和运行命令见[分阶段训练示例](https://github.com/1-Vast/LatentWorld/blob/b5fae52198ad5aa68650d35f8c70ec43fca979ca/research/2026-12-02-core-integration/USAGE.md)。

`evaluate-rollout` 单列共享前段、仅末动作不同的实测分支，并比较同输入直达、训练群体平均响应、错换预测中态和实测重启。在 44 个留出姐妹克隆上，训练群体平均响应的分支差 RMSE 为 0.70122，十轮研究模型经预测中态续推为 0.70911。对新群体选择后续动作仍待验证。[v4 实验与验收结果](https://github.com/1-Vast/LatentWorld/blob/b5fae52198ad5aa68650d35f8c70ec43fca979ca/research/2026-12-02-v4-integration/REPORT.md)

## 安装与验证

需要 Python 3.10 或更高版本。依赖由 `pyproject.toml` 管理。

```bash
python -m pip install -e .
python -m pip install -e ".[test]"
python -m pytest -q
lcwm smoke --out runs/smoke --pretrain-steps 6 --fit-steps 12 --device cpu --seed 7
```

`smoke` 使用合成数据验证命令行、训练、预测和评估流程。处理本地数据时，可使用 `python -m pip install -e ".[data]"` 安装数据依赖。

## 使用入口

- `main.py` 提供命令行入口，使用 `lcwm --help` 查看命令。
- `configs/` 提供模型配置，`examples/` 提供输入模板。
- `cross_environment_estimability()` 位于 `src/tasks/rna_evaluation.py`，返回剔除干扰方向后的训练设计秩与各目标查询的相对残差。
- 数据准备与字段说明见 [PREPARATION.md](docs/PREPARATION.md) 和 [DATA_CONTRACT.md](docs/DATA_CONTRACT.md)。
- 来源与依赖说明见 [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md)。


## 群体隐状态推演

`LatentWorld.population_state()` 在固定编码器、基因面板和归一化下提取有效细胞的平均隐状态。使用等时间间隔的训练群体状态对与数值输入拟合 `AffinePopulationTransition`，可递推绝对状态或相对共享机制下参考轨迹的差。

```python
from src.world import AffinePopulationTransition

world.eval()
source = world.population_state(source_populations).cpu().numpy()
target = world.population_state(next_populations).cpu().numpy()
transition = AffinePopulationTransition(source, training_actions, target)
result = transition.rollout(initial_state, future_actions)
states = result["prediction"]
valid_steps = result["supported_prefix"]
```

`initial_state` 为一维状态向量，`future_actions` 为 `[步数, 输入维度]`。自然演化可使用零列动作。`prediction` 在首个缺少训练设计支撑的步骤及其后返回 `NaN`，`nominal` 保留最小范数算子的诊断轨迹。行空间支撑只约束给定共享仿射模型族内的解。真实时间尾留出尚未证实可靠外推，五步验证来自合成数据。

实验协议、真实数据回放与合成复现见 [research 分支](https://github.com/1-Vast/LatentWorld/tree/research/research)。
