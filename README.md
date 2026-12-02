# LatentCellWorld v4.0.0

三十轮后，两步研究模型在 44 个留出克隆的 RNA 分支差上达到 0.70125，训练组几何中位响应为 0.69987。正式评估已加入该共同响应基线。[研究结果、可运行权重与例子](research/2026-12-02-world30/REPORT.md)

v4 用起点 RNA 表示群体状态，按实际时长和给定处理复用同一转移。`evaluate-rollout` 单列共享前段、仅末动作不同的实测分支，并在相同留出群体上比较训练平均响应、直达、错换与实测重启。十轮外折实验仍由平均响应领先，个体化下一动作选择处于研究阶段。[v4 结果与 Stage 1、Stage 2 能力清单](research/2026-12-02-v4-integration/REPORT.md)

`lcwm --version` 显示软件版本。新写入权重另存软件版本号，原有 `lcwm.world.v5` 格式的权重可以直接加载。

LatentCellWorld 在隐空间中建模固定实验协议下的细胞群体干预终点分布，支持非配对群体观测。核心代码位于 `src/world/`，药物 action 接口位于 `src/drug/`。

## RNA 群体状态与多步转移

模型可用实际小时推进群体状态。起点日期缺失时，从当前 RNA 和同一培养条件的训练参照估计起点；给定日程后可开环预测多个时点。[四项各十轮的比较与使用方法](research/2026-12-02-time-core/REPORT.md)

从起点 RNA 初始化，按已知动作和实际时距重复调用共享转移。只有少量自然发育群体均值时，可单独训练低秩预测器，并与同输入直接岭比较。实验涵盖非配对 ATAC 的训练期作用、实测多步 RNA 和单药迁移。[七项合并与十轮架构实测](research/2026-12-02-core-integration/REPORT.md) · [使用方法与可运行命令](research/2026-12-02-core-integration/USAGE.md)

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
- `cross_environment_estimability()` 位于 `src/world/evaluation.py`，返回剔除干扰方向后的训练设计秩与各目标查询的相对残差。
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
