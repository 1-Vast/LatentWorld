# 如何核对这一轮研究

[架构和去留](REPORT.md) · [主张边界](evidence/audit.md) · [研究顺序](log/iterations.md)

## 环境与位置

- 训练、推理、归档级预测、矩阵和权重只在授权服务器。工作根为 `/root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV`，第二份计算目录为其中的 `replay/`。交付子目录 `archive/` 是小文件快照。旧数据路径在[输入定义](sources.py)、[原生训练依赖](retrain_reference.sh)和各研究的来源清单中记录，不包含连接口令。
- [环境记录](evidence/environment.json)与[设置](env.sh)采用 Linux、Python 3.10.8、NumPy 1.26.4、Torch 2.1.2+cu118。原生模型与方向实验用同机的 `$D/latentcellworld_validation_20261130/mirror/venv/bin/python`，Torch 2.5.1+cu121，并令 `PYTHONPATH=$PWD`。运行脚本限定 CPU 线程。计时比较限于同一硬件与执行方式。
- [上游比对](evidence/upstream.json)逐文件锁定当时 GitHub 主分支的模型、转移、紧凑表示、物理时钟、导出入口和研究分支的原有索引。工作区是展开的源文件。未把整个目录说成某个 Git 提交。新增的[配对条件接口](../../../src/world/paired.py)采用独立导入，[测试](../../../tests/test_paired.py)随附。原生训练或默认推理没有切换到候选。

## 先验收，再决定是否重跑

从研究根运行。小文件包的校验和只覆盖代码、报告和轻量证据。原始数据库、逐项核查记录和自引用摘要不计入该清单。完整结果使用分研究清单。

```bash
set -eu
cd /root/autodl-tmp/lcw_evidence_memory_20261212.hjNxgV
(cd archive && sha256sum --quiet -c evidence/package.sha256)
source env.sh
"$P" -B verify_archive.py
```

[检查器](verify_archive.py)先查每份复算回执里的清单摘要、条数和重叠文件的一致性，再按文件名核验主目录、复算目录两边的内容。同一个文件在几个阶段反复检查时只计一次。逐文件一致不能证明统计设计正确。预测、标签、重启与拆分另有专用核验。

## 选择一项复现

| 范围 | 脚本或说明 | 复现证据 |
|---|---|---|
| 原有图和生产训练链 | [训练出处](analysis/release-path.md)、[历史重跑](retrain_reference.sh)、[相同更新预算](PRETRAIN.md) | [原版](evidence/official_reproduction.json) · [规模](evidence/scale_reproduction.json) · [抽样重放](evidence/position_archive.json) |
| 早期 A–E 的计算和历史对照 | [隔离复跑](repeat.sh)从[原始面板](sources.py)开始，需要同一目录中的实验卡及已锁输入 | [929 项核验](evidence/reproduction.json) · [预先门槛](evidence/targets.md) |
| F–K、直接法和半权重 | [F](evaluate_f.sh)、[G 拟合](train_g.sh)、[G 评估](evaluate_g.sh)、[展开重放](half_replay.py) | [F](evidence/spectral_reproduction.json) · [G](evidence/family_reproduction.json) · [H](evidence/moment_reproduction.json) · [I](evidence/trust_reproduction.json) · [J](evidence/pooled_reproduction.json) · [K](evidence/channel_reproduction.json) |
| 真实切换、等待与第三段 | [四臂完整命令](POSITION_RUN.md)、[延迟与撤除](GRAM.md)、[第三次事件](RENEWAL.md) | [四臂 390 项](evidence/placementstudy_reproduction.json) · [从原表复现 360 项](evidence/placement_recipe.json) · [延迟](evidence/angles_reproduction.json) · [回流](evidence/feedback_reproduction.json) |
| 方向目标、压缩、真实中态重启和双读出 | [独立目录命令](DIRECTION_RUN.md)、[四格设计](DIRECTION.md) | [从原输入或既定分支表复现](evidence/orientation_recipe.json) · [后代与头部对照](evidence/biddy_extra_recipe.json) |
| 人群时序和跨域后段 | [U](DISTINCT.md)、[短路径界限](DEPTH.md)、[Q](BRIDGE.md) | [分布](evidence/distinct_reproduction.json) · [三步](evidence/depth_reproduction.json) · [后段迁移](evidence/br_new_reproduction.json) |
| 功能和药物用途 | [实测范围](analysis/function-summary.md)列每个估计对象和可用信息 | [变体](evidence/response_reproduction.json) · [组合](evidence/combination_reproduction.json) · [跨板](evidence/cycle_reproduction.json) · [时序](evidence/sequence_reproduction.json) |

请在新的计算目录按相应步骤执行拟合。各任务的原有锁定文件和数据依赖应从只读档案取用。`repeat.sh` 仅覆盖早期支线。它从先前档案重建父模型，生成[旧版 C 调度](driver_at_c.py)，检验历史版本后再接续。不能用它替代单独锁定的实际动作和方向试验。多项研究依赖同机既有档案，以上没有承诺脱离这些输入在另一台主机上直接重现。

## 工程验证与存储说明

[190 个测试](evidence/test_suite.json)通过。[开发](evidence/api_dev.json)、[历史测试](evidence/api_test.json)、[跨域](evidence/api_transfer.json)的配对接口共核对 11,388 次查询，对照计算的最大绝对误差小于 \(1.4\times10^{-13}\)。[另三项查询](evidence/new_api.json)单列。它们验证接口和双精度算术，不能证明预测优于直接法。

在磁盘占用较高时，只对本次已经独立计算且校验相同的 1,175 个预测档使用[只读硬链接](sealed_storage.py)。两个目录名都保留，共用 41,982,092,085 字节内容。[再次校验](evidence/storage_audit.json)确认路径、模式和摘要。它们并非两份物理备份。独立计算的依据是合并前的清单，后续同一 inode 的重复读取不能算作独立重跑。对新方法应另建目录。
