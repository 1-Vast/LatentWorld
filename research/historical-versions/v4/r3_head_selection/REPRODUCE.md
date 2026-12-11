# 本地复现

从本目录运行。使用当前项目保留的公开观察摘要。本机使用 Python 3.14.4、NumPy 2.4.4 和 CPU PyTorch 2.12.0。所有运行的输出目录都需为新目录。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$archive = '../r3_followup/observational/evidence/observed_summary'
python -B run.py --prepare "$archive.json" --splits split.replay.json
python -B run.py --data "$archive.npz" --splits split.replay.json --out evidence/cpu_replay
python -B run.py --data "$archive.npz" --splits split.replay.json --out evidence/blind_replay --check-labels
python -B mean_only.py --data "$archive.npz" --splits split.replay.json --benchmark evidence/cpu_replay --out evidence/mean_only_replay
python -B ridge_head.py --data "$archive.npz" --splits split.replay.json --results evidence/cpu_replay --out evidence/ridge_head_replay.npz
```

标签替换复现将测试目标改变为极端值。其选参和预测应与正常复现一致。根据逐群体评分可复算每个依赖分量及等权测试 RMSE。计时用于设备内对照。

[报告](REPORT.md) · [SHA‑256 清单](SHA256SUMS)
