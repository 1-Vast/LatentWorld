# 服务器复算入口

以下命令从已授权服务器运行，使用原实验的实测矩阵。先定位本次研究脚本目录，将环境变量 `RESEARCH` 指向其中的 `2026-12-04-world-core`。使用新的临时输出目录可以保留归档结果。成立的关键检查见[独立复核](evidence/REVIEW.md)。

```bash
set -eu
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
L=/root/autodl-tmp/lcw_nativebranch_20261204.ep0kPF/cells.npz
R=$(mktemp -d /root/autodl-tmp/lcw_core_replay.XXXXXXXX)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" "$RESEARCH/distribution/population.py" "$R/distribution"
"$P" "$RESEARCH/update/experiment.py" "$R/update"
"$P" "$RESEARCH/lineage/run.py" "$L" "$R/results"
"$P" "$RESEARCH/lineage/verify.py" "$L" "$R"
"$P" "$RESEARCH/lineage/export.py" "$L" "$R"
mkdir "$R/confirmation"
"$P" "$RESEARCH/confirmation/hspc.py" freeze "$R/distribution" "$R/confirmation/config.json"
"$P" "$RESEARCH/confirmation/hspc.py" score "$R/confirmation/config.json" "$R/confirmation"
"$P" "$RESEARCH/evidence/check_confirmation.py" "$R/confirmation"
```

造血核验另有直接读取 GEO 发布者原文件的脚本，依赖同项目已有的 `multiome_read.py`。授权服务器上该读取器位于 `/root/autodl-tmp/lcw_three_tests_20261202a`，运行时把该目录加入 `PYTHONPATH`。读取器需要 h5py、requests 和网络连接。公开归档中的[原有读取器](../../world-model-core/2026-12-02-three-tests/multiome_read.py)可用于同样的验证。

完整归档见 `/root/autodl-tmp/lcw_distribution.jhu6K5Qf`（亚群模型）、`/root/autodl-tmp/lcw_forecast_memory.sQOobWpT`（多时距模型）、`/root/autodl-tmp/lcw_world_core_lineage.GRT0RB32`（分支和人造血确认）。亚群权重可直接加载并从真实起点细胞前推；权重重放覆盖 242 条轨迹。LARRY 的五份权重覆盖全部 143 个克隆的两条路径。人造血确认的 `pred.npz` 留有终点、基因与供体顺序。各研究沿用本身的数据坐标及误差口径。
