# LatentCellWorld v5 远程验证报告

2026 年 11 月 30 日，北京时间。验证对象是服务器 `/root/autodl-tmp` 中的 LatentCellWorld v5。附件《LatentCellWorld Phase IV Pilot Protocol》作为实验设计参考。用户的直接授权确定了远程验证目标、研究材料的位置和本地核心代码的同步条件。附件 SHA-256 为 `d461dbaecbd077a85ed536c858f4c2d2d1b6214161babb48f226aa8fc8f594ae`。执行口径见 [验证协议](protocol.md) 和 [Tabula 补充协议](tabula_protocol.md)。

## 部署与故障处理

| 现场问题 | 诊断与处理 |
|---|---|
| 旧端口与凭据 | 用用户指定端口连接。登录前验证主机指纹与仓库已有固定值相同。旧的本地凭据无法认证，用户本次提供的凭据可用。 |
| SSH 非交互 shell 找不到 `python` | 首轮使用 `/root/miniconda3/bin/python` 的绝对路径，确认 Linux x86_64、Python 3.10.8 和 RTX 4090，设备报告 49,140 MiB，驱动 580.105.08。 |
| PyTorch 2.1.2、缺少测试依赖 | 首轮训练在 `torch.amp.GradScaler` 退出，`pytest` 无法启动。将正式验证放入独立虚拟环境，安装满足 `pyproject.toml` 的版本。兼容诊断在运行进程中临时映射旧版 GradScaler，GPU 三种子及 BF16 通过，旧版 CPU autocast 仍报错。使用正式环境的完整复跑判定支持状态。 |
| 大体积依赖下载 | 直接索引的吞吐过低。改用镜像分段下载，Torch wheel 比对官方发布索引的 SHA-256，CUDA 依赖比对 PyPI 发布摘要。保留首轮及恢复日志。 |
| 坐标和分组字段表现形式不同 | SpatialCorpus 将坐标放在 `obs`。Cuomo 元数据表头比记录少一个前导行索引字段，修正列对齐后重新计数。Jerber 使用旧版结构化 `obs`，直接读取实体列计算连通分量。 |

两端比较覆盖 `main.py`、`pyproject.toml`、`src`、`tests` 和 `validation` 的 42 个指定文件，首轮 SHA-256 全部一致。源文件清单及原始故障日志用于复核。远程运行产物写入 `/root/autodl-tmp/latentcellworld_validation_20261130`。[本地源文件清单](evidence/local.sha256) · [首轮状态](evidence/initial/evidence/status.tsv) · [兼容环境状态](evidence/legacy_diagnostic/evidence/status.tsv)

## 数据核查

| 附件阶段 | 现场发现与证据范围 |
|---|---|
| E0 数据与输入契约 | 远端文件清单与 HDF5 结构已检查。元数据打开和尺寸只能确认文件可读取的部分。对 Tabula 的实际训练子集核对了采样行 raw counts、训练限定的基因选择和物理样本边界。 |
| E1 静态 RNA | Tabula 原文件为 1,136,218 × 60,606，含 24 个供体标识。工程验证集中在同一组织和 assay，按供体独立拆分，真实数据结果见后文。 |
| E2 方向性群体预测 | Cuomo 元数据 36,044 行，4 个实测阶段 day0–day3，125 个 `donor` 标签，28 个 `experiment` 标签，尚需将矩阵和元数据对齐后冻结生物学口径。Jerber `obs` 205,416 行，`var` 32,738 行，213 个供体、17 个培养池、3 个时间代码，250 条供体与池关联仅形成 3 个连通分量。严格联合留出需要保留整个分量。此次完成元数据诊断，独立 E2 probe 与历史分数复现仍缺实验结果。 |
| E3 空间 | 五个 H5AD 含 `obs.x/y`、`obs.x_centroid/y_centroid`。脑有 3 个 donor–library 组合，其余每文件 1 个。坐标来源、单位、原始切片去重和跨切片独立性仍需核定。原始脑组织 ZIP `.part` 未纳入输入。空间训练对照采用合成几何。 |
| E4 条件终点 | 两个 Parse 文件分别有 10,000 和 100,000 行，各含 12 个 donor、24 个 sample。两档抽样共享供体与样本层级，不能据此得到独立的跨档训练和测试。此处完成文件与实体核查，跨供体真实终点评估未执行。 |
| E5 方向性扩展 | cHSPCTrack 是 1,333 × 36,497 的 metacell 文件，含各天组成字段。现有元数据未提供可信的逐细胞 clone ID。 |
| E6 配对组学 | BMMC 压缩文件解压首部为 HDF5 签名，RNA–ADT 同条目配对和站点隔离尚未核验。 |
| E7 公开终点扩展 | sci-Plex3 有 799,317 × 110,983 的 CSR 表达矩阵。此次仅检查文件结构。LINCS 和 ChEMBL 记录了实际大小与路径。 |

[远端文件和 HDF5 核查](evidence/dataset_metadata.json) · [坐标、Cuomo 与 Jerber 复核](evidence/observational/group_metadata.json)

## 评价口径

合成基准用固定数据 seed 71、训练 seeds 7、17、29。每 seed 训练 small 配置。固定 120 步静态预训练、240 步终点训练、batch 4、cap 24、draws 24 和 6 步 Flow。checkpoint 按各 seed 的验证集选择。评价统计先聚合到条件，再对两个留出条件等权平均。标准差描述固定合成数据上三次训练和抽样的波动，测试单位数为 2。Energy 为训练集标准化表达空间中的有限经验 V-statistic，并除以维数平方根。Δ-RMSE 与终点 RMSE 使用同一个真实参照，数值等价。

Tabula 小规模工程验证保留 9 位供体，按 5 / 2 / 2 划分 train / val / test，供体各抽取 256 细胞。选中组织为 blood，assay 为 10x 3′ v3。512 个基因从训练组 raw counts 的非零频率得到。归一化使用截取基因前的整行计数总和。只使用备份文件中的 primary 细胞、Ensembl ID 和实际样本身份。以相同测试供体上的训练基因均值为最低参照，记录输入完整和掩码两种重建。两个留出供体分别给出描述性结果。该试验覆盖真实 RNA 输入、固定供体划分、训练、checkpoint 和掩码评分接口。

## 正式环境结果

隔离环境使用 Python 3.10.8、PyTorch 2.5.1+cu121、NumPy 1.26.4、pytest 8.3.5、AnnData 0.10.9 和 h5py 3.12.1。`pip check` 通过。所有远端任务在北京时间 12:06:58 前交回退出码 0。CPU 和 CUDA 结果均使用项目原始实现入口。环境详情和完整依赖见 [环境记录](evidence/mirror/evidence/environment.json) 和 [依赖冻结](evidence/mirror/pip_freeze.txt)。

| 检查项 | 结果 |
|---|---|
| 完整回归测试 | 81 passed，6.32 秒。覆盖数据、表示、图、转移、评价和训练到推断接口。 |
| Base / Large | CPU FP32、2,000 基因、3 个源细胞和 3 个生成样本的一次完整前向。参数分别为 58,304,096 和 127,331,472。输出均有限。生成隐空间均值与 anchor 的最大误差分别为 2.01e−7 和 2.38e−7。两组零参照重放的 self 和 neighbor 效应均严格为 0。 |
| CUDA BF16 | small 预训练和终点训练各 6 步，随后以 CUDA 运行评价和预测，四个 CLI 进程均成功。仅用于检查混合精度训练和 checkpoint 的可用性。 |
| 合成空间对照 | 对每个 seed 使用 8 个留出组。保留真实合成几何的训练臂相对打乱训练臂，在 seed 7、17 的 MSE 更低，在 seed 29 接近且略高。三个 seed 的可见邻居均值基线均更低。 |

[退出状态](evidence/mirror/evidence/status.tsv) · [测试日志](evidence/mirror/evidence/tests.log) · [架构证据](evidence/mirror/evidence/architecture.json) · [BF16 日志](evidence/mirror/evidence/mixed_precision.log) · [逐种子空间结果](evidence/mirror/spatial/spatial_report.json)

### 合成终点基准

均值 ± 三个训练 seed 的样本标准差，箭头标注改善方向。每个 seed 的评价包含 2 个留出条件、12 个活跃终点群体行。

| 设备 | 方法 | Energy ↓ | Δ-RMSE ↓ | Δ-correlation ↑ |
|---|---|---:|---:|---:|
| CPU | LatentWorld v5 | 0.25830 ± 0.01680 | 0.48693 ± 0.02430 | 0.28045 ± 0.05887 |
| CPU | Ridge source + action | 0.16969 ± 0.01958 | 0.31973 ± 0.02070 | 0.76239 ± 0.03331 |
| CPU | No action | 0.24871 ± 0.01989 | 0.48034 ± 0.02397 | 0.23790 ± 0.17815 |
| CPU | Persistence | 0.29823 ± 0.01818 | 0.52011 ± 0.01495 | 0.01756 ± 0.04041 |
| CPU | Action shuffle | 0.32380 ± 0.04327 | 0.56690 ± 0.04785 | 0.01353 ± 0.24593 |
| CPU | Source swap | 0.25281 ± 0.01563 | 0.49019 ± 0.01962 | 0.31798 ± 0.02194 |
| CUDA | LatentWorld v5 | 0.28971 ± 0.01348 | 0.52181 ± 0.01798 | 0.21542 ± 0.00921 |
| CUDA | Ridge source + action | 0.16969 ± 0.01958 | 0.31973 ± 0.02070 | 0.76239 ± 0.03331 |
| CUDA | No action | 0.25669 ± 0.03723 | 0.48516 ± 0.05001 | 0.18640 ± 0.31611 |
| CUDA | Persistence | 0.29823 ± 0.01818 | 0.52011 ± 0.01495 | 0.01756 ± 0.04041 |
| CUDA | Action shuffle | 0.34907 ± 0.02785 | 0.59480 ± 0.03003 | −0.02173 ± 0.20924 |
| CUDA | Source swap | 0.28676 ± 0.01459 | 0.52634 ± 0.02612 | 0.25261 ± 0.03114 |

在报告精度内，CPU 结果复现仓库历史记录。两种设备的 LatentWorld energy 均高于 ridge，差距约 52.2% 和 70.7%，各自三个 seed 均落后。打乱 action 会恶化模型结果，但使用真实 action 的 energy 和 Δ-RMSE 仍高于 no-action。源群体置换的 energy 小幅降低，未显示稳健的源状态增益。这些结果只描述该固定数据与预算。设备之间的数值差异同时包含随机序列和训练数值路径的变化。

Anchor 单独预测的 Δ-RMSE 为 CPU 0.55288、CUDA 0.60982。完整生成后的 Δ-RMSE 有所改善，仍高于 ridge 的 0.31973。输入真实终点的 oracle 群体均值重建 RMSE 为 CPU 0.15691、CUDA 0.16628。两组诊断显示冻结表示和解码器能重建部分终点信息，当前预测位置仍有显著描述性差距。Anchor 对照生成的是点质量，不能单凭其 energy 降幅归因 Flow 超过经验残差。现有结果没有验证真实终点响应增益。

[CPU 三种子及对应逐行证据](evidence/mirror/benchmark_cpu/summary.json) · [CUDA 三种子及对应逐行证据](evidence/mirror/benchmark_gpu/summary.json) · [原仓库历史记录](../../../docs/VALIDATION.md)

### Tabula Sapiens 静态 RNA

9 位供体共 2,304 个细胞，来自 24 个物理样本。模型在 CUDA FP32 完成 200 步预训练。验证损失在第 50、100、150、200 步分别为 2.27896、1.63138、1.18966、0.95164，选用第 200 步 checkpoint。测试各供体包含 256 个细胞。以下 RMSE 位于训练基因标准化的 log1p 表达空间。

| 留出供体 | 全输入重建 | 全输入均值参照 | 掩码基因重建 | 掩码均值参照 |
|---|---:|---:|---:|---:|
| TSP2 | 0.72844 | 0.91275 | 0.73210 | 0.89963 |
| TSP7 | 0.69942 | 1.13699 | 0.71873 | 1.09972 |

两位留出供体的完整及掩码重建误差都低于训练均值。试验使用默认计算分组，预算为 512 个基因和单训练 seed。与附件的正式 E1/E2 设计相比，这里缺少真实程序、容量匹配自编码器、随机程序等归因对照，也没有未来目标标签。当前结果支持真实数据静态预训练链路可用，H1 的程序增益和动态预测证据仍待独立试验。早期兼容诊断的候选细胞曾按文件行顺序截取，正式运行改为按预先生成的随机次序截取，并用正式环境重训重评。

[分组与基因清单](evidence/observational/tabula/tabula_manifest.json) · [输入准入](evidence/observational/tabula/tabula_audit.json) · [验证与测试数值](evidence/observational/tabula/tabula_test.json) · [原始文件 SHA-256](evidence/observational/tabula_source.sha256) · [生成档案与检查点 SHA-256](evidence/observational/tabula/tabula_outputs.sha256)

## 复现与审阅

从远端项目根目录运行以下命令。`RUN` 下已有本次使用的验证脚本、虚拟环境和结果。另建一个工作子目录后，可保存新的复跑日志和模型文件。

```bash
RUN=/root/autodl-tmp/latentcellworld_validation_20261130
cd /root/autodl-tmp
PY="$RUN/mirror/venv/bin/python"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" -m pytest -q -ra -p no:cacheprovider
LCW_PYTHON="$PY" bash "$RUN/mirror/run.sh"
LCW_PYTHON="$PY" bash "$RUN/observational/run_tabula.sh"
```

最后两条命令会在已有远程位置写入结果。保留原始运行时，复制脚本到相同层级的新目录后再执行。全量覆盖的原始接收清单分别在 [正式运行](evidence/mirror/transfer.sha256)、[数据与静态 RNA](evidence/observational/transfer.sha256)、[首轮错误](evidence/initial/transfer.sha256) 和 [旧依赖诊断](evidence/legacy_diagnostic/transfer.sha256)。合成运行的远端模型权重和输入未复制到本地，可按 [远端产物哈希](evidence/mirror/evidence/remote_checkpoints_and_inputs.sha256) 定位。项目源码在验收时再次核对 42 项哈希。本地审阅材料留在 `research`，核心 `src` 的实测 SHA-256 与执行前一致。
