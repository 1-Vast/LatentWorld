# 实验位置与复核

本轮的训练、推理、完整预测与参数都在授权服务器。正式研究目录为 `/root/autodl-tmp/lcw_branch_contrast_20261202`。主模型使用 CPU 单线程，对比沿用原检查点的参考实现。四套研究输入的来源、参数、预测、执行脚本和复核结果可按字节数和 SHA-256 查找。[59 个文件的服务器清单](results/inventory.json)

| 服务器路径，相对正式研究目录 | 保存内容 |
|---|---|
| `official/` | 15 轮决策、全部候选权重、开发集完整预测、冻结校正头、直接岭、划分、6 组评价的逐样本逐基因值及排除目标细胞系后的重拟合 |
| `clone/` | 姐妹克隆的折外校准参数、实测或预测中态的结果、克隆交换矩阵和完整分支预测 |
| `wot/` | 两批培养、18 个晚期共同日期、128 个基因的预测、实测端点及日期 |
| `checks/` | 主实验权重与评分独立核验、既有结果复算、克隆核验、样本与参照重用检查 |
| `project/research/2026-12-02-branch-contrast/` | 实际执行的研究程序和开发协议 |

在上述程序目录使用服务器 Python 3.10；NumPy、SciPy、PyTorch 版本见清单。主实验还使用历史项目的 sklearn、h5py 与 RDKit 环境。保存结果到新的服务器输出目录可按以下顺序重放。

~~~bash
root=/root/autodl-tmp/lcw_branch_contrast_20261202
code="$root/project/research/2026-12-02-branch-contrast"
stage=/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug
old=/root/autodl-tmp/lcw_three_tests_20261202a
out=$(mktemp -d "$root/replay.XXXXXXXX")
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPATH=/root/autodl-tmp/lcw_server_rollout_20261201/deps:/root/autodl-tmp/lcw_three_tests_20261202a/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$code/run.py" --stage "$stage" --out "$out/official"
python -B "$code/verify_branch.py" "$out/official"
python -B "$code/paired_errors.py" "$stage" "$out/official"
python -B "$code/robustness.py" "$stage" "$out/official"
python -B "$code/coverage.py" "$stage/panel.npz" "$out/official/parents.json" "$out/coverage.json"
python -B "$code/clone_reuse.py" --archive "$old" --out "$out/clone"
python -B "$code/verify_clones.py" "$out/clone" "$old/larry.npz"
python -B "$code/wot_reference.py" "$root/project/research/2026-12-02-time-model/wot.npz" "$out/wot"
~~~

## 接收的三项研究

另一研究的来源目录为 `/root/autodl-tmp/lcw_three_tests_20261202a`。其中 `REPORT.md`、`PROTOCOL.md`、`CLONE-PROTOCOL.md`、`MULTIOME-PROTOCOL.md`、`MODALITIES.md`、`REMOTE-ARTIFACTS.md` 与 `selected-readouts.json` 记录七个数据来源、冻结设计、选定参数和读出复核。工作站原件在 `D:/cell/projects/LatentCellWorld/research/2026-12-02-three-tests/`。本轮用单独目录 `checks/admitted/` 调用该研究归档的两个核验程序，从真实终点重新计分。[373 项主复核](results/prior-study-verification.json) · [120 项多组学复核](results/prior-multiome-verification.json)
