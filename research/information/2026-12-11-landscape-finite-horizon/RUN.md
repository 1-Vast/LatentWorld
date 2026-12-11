# 授权服务器复算

远程目录为 `/root/autodl-tmp/lcw_landscape_finite_horizon_20261211`。DLA 的原始 CSV、训练的生成元、同一切点下的各个计划全量预测和实测标签保存在远程。本地保留研究报告、协议、可执行脚本、官方清单、逐实验汇总和校验记录。Figshare 官方文件列表已固定到版本 1，程序逐文件核验字节数和官方 MD5，并登记到 SHA-256。

## DLA 共享概率流

在远程归档目录执行。拟合用 Python 3.10.8、NumPy 1.26.4、SciPy 1.14.1 和单线程 BLAS。

```bash
bash run.sh runs/confirmed
bash run.sh runs/refit
diff -qr runs/confirmed runs/refit
```

每次运行产生两个留出日期的 NPZ、评分 JSON 和复核 JSON。NPZ 按留出协议保存四态与五态生成元、缓存状态、实测端点和全过程预测。独立复核使用生成元的均匀化展开实现矩阵指数，重建各分支与切后变化，验证概率质量、区间组合、实际评分和缓存复用。536 项检查的最大绝对差为 1.06×10⁻¹⁵。两次独立运行产生逐字节相同的文件。[输入清单](DLA_FIGSHARE_29155280.json) · [评分](DLA_scores.json) · [复核](DLA_verification.json)

## ERK 波动对照

在同一远程目录执行，初始面板来自已授权的既有归档。两次运行的评分和逐窗口输出均作逐字节比较。

```bash
export PYTHONPATH=/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/embedding_deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in summary replay; do
  /root/miniconda3/bin/python -B spread.py \
    --panels /root/autodl-tmp/lcw_state_reuse_20261202/pulses \
    --predictions "runs/spread/${run}_predictions.npz" > "runs/spread/${run}.json"
done
cmp runs/spread/summary.json runs/spread/replay.json
cmp runs/spread/summary_predictions.npz runs/spread/replay_predictions.npz
sha256sum -c runs/archive.sha256
```

校验清单按服务器相对路径登记。完整预测在服务器归档。[ERK 研究报告](spread/REPORT_SPREAD.md) · [服务器归档校验清单](archive.sha256)
