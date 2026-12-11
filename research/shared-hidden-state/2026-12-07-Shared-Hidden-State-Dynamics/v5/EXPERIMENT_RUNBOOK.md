# LW-STATE-007 复跑

作业根目录为 `/root/autodl-tmp/lw_state_007/20261208`。使用已验证的解释器 `/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python`。保留已有运行，启动新复跑目录。各源及实际样本身份索引见 `DATA_AUDIT.md`。

- E03 使用 `scripts/e03_optimization.py`、`configs/e03_optimization.json`。准确的历史 v4 CPU 对照命令见 `evidence/optimization_scaling/README.md`。
- E04 的 `scripts/e04_prepare.py`、`scripts/e04_run.sh` 和 `scripts/e04_mix.sh` 对应远端 `e04/code/`。配置、供体角色、外部编码器许可及 checkpoint 见 `evidence/e04/REPORT.md`。
- E05 使用 `scripts/e05_response.py`、`scripts/e05_score.py`。复跑、重复块、checkpoint 导出及 A/B 头语义见 `evidence/response_pretraining/RUNBOOK.md`。

```bash
cd /root/autodl-tmp/lw_state_007/20261208/natural
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$P" natural_gpu_rankfix.py --out replay-pca
"$P" natural_gpu_rankfix.py --out replay-inherited --representation inherit \
  --checkpoint ../e04/results/a2-full-s19/step-5000.pt \
  --axis ../e04/data/axis.tsv --model-dir ../e04/code
"$P" score_natural.py replay-inherited replay-inherited-summary.json
"$P" natural_reader.py --out replay-kernel --load-run replay-inherited --reader-kernel \
  --representation inherit --checkpoint ../e04/results/a2-full-s19/step-5000.pt \
  --axis ../e04/data/axis.tsv --model-dir ../e04/code --arms bptt direct --fractions 1
```

复跑 D1→D2 时，将 checkpoint 替换为已验的 `../e05/results/warm/hold_rep1/B2_true_response-s19/encoder.pt` 或明确指定的匹配对照。所有迁移臂一致加 `--mask-coverage-npz /root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz --arms bptt direct`。原始旧 PCA 运行 `pca` 的 22 窗含部分零奇异方向，正式复核使用 `pca_rankfix`。

```bash
cd ../flow
PYTHONPATH=/root/autodl-tmp/lw_protocol_20261207/upstream "$P" flow_ablation.py --out replay-flow
```

自然重算使用保存预测核查逐边普通臂 MSE，错换平均及能量和对齐来自日志。D1 已另做 checkpoint 独立重放。E04 已分别核对断点恢复的权重、优化器和样本曝光。报告生成入口 `scripts/build_report_docx.py` 接收 `EXPERIMENT_REPORT.md` 与新 Word 输出路径。

E13 的局部 Jacobian 和精确误差分解用原有 82 窗权重重放。`src/natural_gpu.py` 对应远端 `natural_e13.py`。以 `--load-run inherit --rollout-diagnostics --arms teacher stopped bptt mixed independent rank4 --fractions 1` 重放三个固定种子，沿用上方继承臂的轴和检查点参数。原始逐边结果 SHA-256 为 `2f9df675054b4303b6da3fb52415acf1f1d8ebcb88a7936310a51eec5d6df6bc`。本地 `evidence/rollout_error_summary.json` 保存分角色和模型的培养与轨迹加权汇总。

E12 复放使用远端 `natural_e12.py` 和 `score_e12.py`，分别对应本地训练入口与评分器。继承臂用 `--load-run inherit --archive-swaps --arms bptt --fractions 1`，其余参数沿用继承臂。完整错换预测位于远端 `natural/e12_swaps/predictions.npz`。本地 `evidence/independent_reader_replay.json` 为重新评分结果。

E08 微调对照用远端 `natural_adapt.py` 与 `score_adapt.py`，继承三组匹配 checkpoint，保留相同基因掩码，增加 `--adapt-steps 200 --arms bptt direct --fractions 1 --archive-swaps`。下游训练步数、两步窗口和三个种子沿用原值。完整结果在 `natural/adapt_{d0,b1,b2}`，本地汇总 `evidence/d2_encoder_adaptation.json`。

E06/E16 调度对照使用远端 `natural_joint.py`，同目录放置 `e05_response.py`，将 `../e04/code` 加入 `PYTHONPATH`。以 D0 权重和匹配掩码启动，加 `--joint-schedule sequential` 或 `--joint-schedule interleaved`，并指定 `--adapt-steps 200 --arms bptt direct --fractions 1 --archive-swaps`。用 `score_adapt.py` 重算预测及错换。两臂本地汇总在 `evidence/d1_d2_joint_schedule.json`。

E15 分布复放使用上述相同环境，在 `flow/` 运行 `"$P" flow_distribution.py --replay main/flows.pt --out distribution-replay`。需要相同上游 `PYTHONPATH`。本地指标和按培养轨迹的汇总在 `evidence/flow_distribution.json`。首次分布复放的错误日志保留在远端 `flow/distribution.log`。

E10 使用 `natural_operator_control.py` 继承 D0 checkpoint，选择 `--arms rank8 rank8_fixed --fractions 1`，用 `score_adapt.py` 复算，结果索引 `evidence/operator_control.json`。

E10 近参数量对照使用 `src/natural_gpu.py` 对应远端 `natural_capacity_control.py`，沿用继承命令并增加 `--arms rank8 mlp41 mlp42 --fractions 1 --archive-swaps`。用 `src/score_natural.py` 复算远端 `natural/capacity_control_v1`。本地保存 `evidence/operator_capacity_run.json` 和 `evidence/operator_capacity_summary.json`。

E07 D1 规模迁移使用 `e05/results/{scale-5,scale-21,scale-compute}/hold_rep1/B2_true_response-s19/encoder.pt`，固定 D2 82 窗，运行 `--arms bptt direct --fractions 1` 并使用原有匹配基因掩码。远端固定同名 `natural/transfer_scale-*`，本地汇总在 `evidence/d1_scale_d2_transfer.json`。

E09 原生复放运行 `native_strict_replay.py`，位置为 `natural/`，参数依次为 `/root/autodl-tmp/lw_protocol_20261207`、`/root/autodl-tmp/lw_state_002/code` 和输出 JSON，使用 E15 的上游 PYTHONPATH。已验结果 `natural/native_strict_with_reader.json`。

GSE114412 外部 GPU 复跑使用 `src/gse114412_external.py`（远端 `external_gse114412/gse114412_controls.py`），参数依次为数据目录、D0 checkpoint、基因轴 TSV、冻结 `probe.py` 所在目录、输出 JSON 和阶段编号 5 或 6。加 `--reset` 运行随机编码器对照。远端脚本目录与 e04 `code/` 加入 PYTHONPATH，保留同一 `natural_gpu.py`。结果见 `evidence/gse114412_controls.json`。

HUES8 三步外部训练在 GSE114412 控制命令基础上增加 `--three-step`，远端归档入口 `gse114412_three.py`。任务使用相同三段实测状态标签与评测面板。本地按步与批次指标为 `evidence/gse114412_three_step.json`。

S6 观测校准以原外部 GPU 命令增加 `--calibrate`，远端入口 `gse114412_calibration.py`。用 `src/gse114412_calibration_score.py` 接收运行 JSON 和汇总路径，独立选择每个外层折的单一混合权重。

E16 历史功能归档用 `src/functional_branch_archive_audit.py` 接收 `/root/autodl-tmp/lcw_branch_native_functional_20261204a/out` 与新 JSON 输出路径，归档哈希和配对重算见 `evidence/functional_branch_archive_audit.json`。

E02/E16 cHSPCTrack 直接分孔审计用 `src/chspc_serial_support.py`。远端在 `natural/` 运行 `"$P" chspc_serial_support.py /root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/clonal chspc_serial_support.json`。本地与远端汇总 SHA-256 均为 `f230aba9dd471a8eafb903f035237a778036b80d9525d18add7887e631af1fae`。

E11 使用 `src/natural_gpu.py` 对应远端 `natural_rfst.py`。在 `natural/` 将 `../e04/code` 加入 `PYTHONPATH`，沿用 D0 继承命令及 D1 匹配掩码，添加 `--rfst --arms d2_only encoder_only shared_basis --fractions 1 --archive-swaps`。使用 `src/score_natural.py` 重算归档 `rfst_basis_v1`，其原始预测 SHA-256 为 `cea8535a89e3acffb759fe559ae0be01922130f1a6e9246f799c80e7bb3d5200`。三种子的 D2 单训与冻结编码共享对照权重逐张量一致，共享臂的左右投影在两个任务的归档权重中逐张量一致。重算覆盖 36 个错换评分分组，最大相对评分误差为 2.03×10⁻⁹。

GSE175634 在 `external_gse175634/` 复跑。使用 `src/gse175634_external.py`、`src/gse114412_external.py` 和 `src/natural_gpu.py`，将 `../e04/code` 加入 `PYTHONPATH`。脚本参数依次为数据目录 `.`、`../e04/results/a2-full-s19/step-5000.pt`、`../e04/data/axis.tsv`、`/root/autodl-tmp/lw_protocol_20261207/code` 和新输出目录。远端原结果目录为 `held-batch-v1`。使用 `evidence/gse175634_inputs.sha256` 核对全部六个输入。汇总 MSE 已与 38 个窗口的逐窗 MSE 重新聚合核对。

GSE242524 在 `external_gse242524/` 复跑。沿用上述环境和前四个参数，将运行入口改为 `src/gse242524_external.py`，第五个参数为汇总 JSON 路径。16 个输入的 SHA-256 见 `evidence/gse242524_inputs.sha256`。正式输出 `held-donor-v2.json`。初跑结束时因 NumPy 整数无法序列化而未生成结果，日志见 `evidence/gse242524_first_attempt.log`。

E14 的 S6 二阶矩更新在 `external_gse114412/` 使用 `src/gse114412_external.py` 对应远端 `gse114412_variance.py`。沿用 S6 校准命令，将开关改为 `--variance-update`。正式远端结果 `variance-update-v1.json`。与 `evidence/gse114412_calibration_raw.json` 中全部 54 个同键记录的旧指标逐项相等。

S6 未见整数周间隔实验在 `external_gse114412/` 使用 `src/gse114412_interval.py`，沿用 S6 环境，参数依次为数据目录、D0 checkpoint、基因轴 TSV、冻结 `probe.py` 所在目录和输出 JSON。远端正式结果为 `interval-v1.json`，本地汇总保留三批、三种子、四套日程和两种目标的 72 条记录。

E04 分布式恢复在远端 `e04/` 复跑。保留原 `code/e04_train.py` 作单卡参照，将当前 `scripts/e04_train.py` 上传为 `code/e04_train_ddp_check.py`，将 `tests/e04_ddp_verify.py` 上传为 `ddp_check/verify.py`。在新的结果目录运行 `tests/e04_ddp_run.sh` 的命令。原复跑保存在 `ddp_check/`，最终回执见 `evidence/e04/ddp_validation.json`。

E04 重建梯度对照将当前训练入口上传为 `code/e04_train_ddp_reduction.py`，将 `tests/e04_ddp_reduction.py` 上传至 `ddp_check/`，在 `e04/` 执行 `"$P" -m torch.distributed.run --standalone --nproc-per-node 2 ddp_check/e04_ddp_reduction.py ddp_check/reduction.json`。修正后的完整恢复复跑位于 `ddp_reduction_check/`。多进程检查点记录了新的损失归一方式，较早的多进程检查点应使用其归档入口续训。

E04 JEPA 全局离散度检验沿用上述双进程测试。当前训练入口远端副本为 `code/e04_train_jepa_global.py`，测试副本 `ddp_dispersion_check/gradients.py` 导入该入口。运行及验证脚本位于 `ddp_dispersion_check/`。当前 JEPA 多进程检查点记录 `dispersion_reduction: global_batch`，早期实验的检查点由其对应归档入口恢复。

外部中态配对差值可在本地执行 `python src/external_reader_sensitivity.py evidence <输出JSON>` 复算。源文件与 SHA-256 记录在 `evidence/external_reader_sensitivity.json`。

中态幅度校准可在本地执行 `python src/reader_amplitude_calibration.py evidence/risk_decomposition.json <输出JSON>` 复算。权重只由开发窗的修正能量和对齐估计，历史误差使用锁定的权重。

输入匹配复放沿用 E12 冻结继承臂，另加 `--reader-match-prediction`。远端训练入口为 `natural_matched_reader.py`，输出目录为 `natural/matched_reader_v1`。用 `src/score_natural.py` 重算两组读出的历史结果。

S6 跨批次读出沿用 E14 的外部环境、检查点和阶段 6 数据，使用 `src/gse114412_external.py` 对应远端 `gse114412_crossfit.py`，传入 `--crossfit-reader`。远端汇总为 `external_gse114412/crossfit-reader-v1.json`。外折评分只取 `train_batches` 含两批的记录。

GSE175634 心肌队列沿用原批次复跑命令并增加 `--crossfit-reader`。远端归档为 `external_gse175634/crossfit-v1/`，`admission.json` 与原整批留出归档字节一致。

NeoLetExe 组成与病理读出使用 `python src/neolet_composition.py <Europe PMC 补充 ZIP> <输出JSON>`。补充 ZIP 可从 Europe PMC 的 `PMC13754576/supplementaryFiles` 接口取得。脚本读取补充表 1、2、10，患者记录保留于原附表，结果中只保存汇总。

NeoLetExe 表达提取使用 `python src/neolet_matrix.py <raw_counts.mtx> <genes.csv> <barcodes.csv> evidence/e04/data_axis.tsv <选择条码CSV> <输出NPZ>`。条码选择表使用 `barcode` 列。输出包含冻结基因轴上的浮点计数和全基因文库总量，供后续归一化。程序对照头部声明的记录数和两个轴检查完整性。

Cuomo 到 HUES8 迁移使用 `src/cuomo_hues8_transfer.py`。在远端 `external_gse114412/` 沿用 S5 环境，依次传入旧方案根目录 `/root/autodl-tmp/lw_protocol_20261207`、状态方案根目录 `/root/autodl-tmp/lw_state_002`、S5 数据目录、D0 checkpoint、基因轴及输出 JSON。正式结果为 `cuomo-transfer-v1.json`。

当前脚本同时输出目标侧留批次读出，远端副本为 `cuomo_hues8_readout.py`，汇总为 `cuomo-readout-v2.json`。归档 `cuomo-transfer-v1.json` 的全部旧指标在新输出中逐项一致。
