# 服务器上的数据、权重和预测

四项十轮研究的正式训练、留出推理和权重重载都在指定 Linux 服务器运行。以下路径供有该服务器访问权限的合作者使用。项目根为 `/root/autodl-tmp/lcw_time_core_ba8d2e46/project`，作业脚本与总日志在其上一级的 `launch/` 和 `*.log`。所有评分均可追溯到保存的逐群体、逐基因预测。发布仓库提供源码、协议和汇总分数。[逐文件大小与 SHA-256 清单](remote-artifacts.json)

| 研究 | 服务器位置，相对项目根 | 可从此处取得 |
|---|---|---|
| 已知物理时钟 | `research/2026-12-02-time-core/clock/` | `weights/` 中的 20 个候选参数包和 2 个生产模型，以及 40 组留出预测 |
| 旧 Compact、岭与匹配错换 | `remote-results/20261202T083532Z-compare-xwfum3/` | `models/` 中各预算和种子的权重、错换模型与直接岭，`replay/` 中的预测、原始输入和评分脚本 |
| 信息流与原生神经时钟 | `server-results/bottleneck/run.fTHXjQSW/` | 其 `research/2026-12-02-time-core/bottleneck/` 子目录下的冻结读出、原生模型两臂和完整预测 |
| 低维联合 ODE | `remote-results/20261202T083407Z-ode-FKsDxV/` | 40 个候选的参数、岭的参数、完整开环预测和独立积分核查 |
| 起始日缺失 | `server-results/missing/run.sVpE0tpV/` | `models/` 中八种设置各三份权重，`production-predictions/` 中八组完整预测，`LOAD.md` 中的加载说明 |
| 前次时间研究 | `research/2026-12-02-time-model/` | WOT 实测面板、旧模型的三组主预测和五组缺失日预测 |

清单在服务器读取每个文件并计算 SHA-256，共 468 个文件，按路径计 3,703,034,169 字节，包含用于复核的副本。WOT 原始 GEO tar 用于回查六份文库。sci-Plex3 原始 H5AD 是既有 A549 面板的来源，本轮训练直接读取先前提取的面板。每个作业的正式运行目录固定，不受之后的 `latest` 指针变化影响。

复现时，在服务器项目根使用上一级 `launch/` 中的 `clock_job.sh`、`bottleneck_job.sh`、`ode_job.sh` 和 `missing_job.sh`。每个脚本的第一个参数是项目根，`ode_job.sh` 的第二个参数可取 `ode` 或 `compare`，其中 `compare` 使用完成的物理时钟输出。缺失日作业可接收原始 WOT tar 的绝对路径。正式环境为 Python 3.10、NumPy 1.26.4、SciPy 1.11.4、PyTorch 2.1.2+cu118，训练采用 CPU 单线程以匹配既有对照。服务器的 PyTorch 版本低于项目声明的 2.4，原生训练作业对 FP32 下关闭的 AMP 接口作进程内兼容处理。第一次启动时分别遇到旧 AMP 接口和 h5py 搜索路径问题，修正后两项均从头运行并通过验收。测试套件通过全部 118 项。[服务器验收记录](server-results.json)
