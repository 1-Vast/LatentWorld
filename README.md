# LatentCellWorld

LatentCellWorld 在隐空间中建模固定实验协议下的细胞群体干预终点分布，支持非配对群体观测。核心代码位于 `src/world/`，药物 action 接口位于 `src/drug/`。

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
