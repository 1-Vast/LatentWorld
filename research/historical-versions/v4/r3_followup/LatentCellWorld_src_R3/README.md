# LatentCellWorld：R3 核心增量包

日期：2026-11-30。版本：lcw-mechanism 0.3.0。

## 交付范围

这是可独立运行、与现有项目并存的 **src 增量包**，命名空间为 lcw_mechanism。本轮可访问的材料是 R2 报告、结果 CSV 和截图，未获得原 v5 src、原 R2 脚本、检查点与原始训练数据。因此本包不是原 v5 的完整替换，不声称已修改原 transition.py 或已重跑历史 81 项回归。

本包纳入经过本轮数值/工程验证的基础设施：固定坐标与缺失掩码、非配对群体统计、真实空间图契约、action 对照编码、条件设计可识别性检查、独立 RNA 读出、分布指标、数据划分依赖检查、资源释放与研究证据门槛。尚未获得真实数据增益的预测器保留在另一个 research 包。

## 使用

需要 Python 3.10+、NumPy 1.24+、SciPy 1.10+。本轮实测环境见 VALIDATION.md；未在 Windows、CUDA 或原 v5 环境重新运行。

将两个包解压到同一父目录：

~~~
LatentCellWorld_src_R3/
LatentCellWorld_research_R3/
~~~

可直接验证，无需 editable install：

~~~bash
python LatentCellWorld_src_R3/validate.py
python LatentCellWorld_research_R3/validate.py
~~~

集成其他工程时安装这个独立命名空间：

~~~bash
python -m pip install -e ./LatentCellWorld_src_R3
~~~

不要把整个包覆盖到已有 src。保留原始模型实现，先通过适配接口导出冻结表示与群体统计，再运行研究包中的相同信息基线。

## 模块与职责

| 路径 | 功能 | 关键边界 |
|---|---|---|
| world/state.py | 不可变群体状态、加权总体矩、训练集冻结标准化 | 群体不是单细胞轨迹；权重不是独立重复 |
| world/programs.py | 固定 signed program 与可见/测量掩码 | 隐藏基因在全部重叠程序中先剔除；缺失面板进入坐标 ID |
| world/spatial.py | 有物理切片身份的观测图与边 cross-moment | 不跨切片，不接受细胞错序，不由表达或 OT 补造图 |
| world/identifiability.py | nuisance 投影后的秩与可估计性 | ridge 不增加数据识别信息；不证明因果 |
| world/readout.py | 冻结表示的 RNA Ridge 读出与 decoder oracle ladder | oracle 不进预测与模型选择；输出投影明确命名 |
| world/resources.py | Python 3.10 分块 SHA-256、mmap 生命周期 | NPY 视图不得超出上下文；不冒充原 Archive 修复 |
| drug/actions.py | 固定 action 特征、参考对比、剂量单位 | 未知靶点不等于负靶点；context 与 action 分开 |
| evaluation/distribution.py | Energy、MMD、SW1、均值/协方差与支持域 | 没有任意逐细胞 RMSE；默认经验测度 V 统计 |
| evaluation/splits.py | shared control / donor / pool 连通分量划分审计 | 关系键必须真实；无法从不完整元数据证明独立 |
| evaluation/promotion.py | 工程、预测、机制作用、机制复用与新 action 分开判定 | 不自动证明生物学，不覆盖原 src |

## 推荐接入顺序

1. 保留现有冻结编码器接口，统一基因顺序、归一化、measured mask 和 program 版本。
2. 用 PopulationState 与 population_moments 形成源群体状态；目标仅供训练标签与评分。
3. 建立 decoder oracle ladder 与 latent→RNA 直接读出，隔离表示、转移和解码三类误差。
4. 用分组独立单位和固定评价几何替代 cell-level 随机划分或伪配对。
5. 在 research 运行共享算子及其删除、置换、随机、固定/迁移对照。
6. 证据满足预注册条件后，生成 staging 副本，再在真实 v5 源码上完成接口/检查点/回归适配。

数学设计、数据准入与实验决策见研究包中的 R3_RESEARCH_PROTOCOL.md。与 v5 的接入限制见 docs/INTEGRATION_WITH_V5.md。具体晋升格式见 docs/PROMOTION_PROTOCOL.md。
