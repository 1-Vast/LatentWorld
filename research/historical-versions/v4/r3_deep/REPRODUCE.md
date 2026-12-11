# 复现索引

Cuomo 档案由本项目原始归档和面板重建。命令从 `D:/cell/projects/LatentCellWorld/research/v4/r3_deep` 运行，输出目录需为新目录。本地重放使用 Python 3.14.4、NumPy 2.4.4、PyTorch 2.12.0 CPU。第 2、4 轮附录提供各自的输入、依赖和命令。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$archive = Join-Path $env:TEMP ('lcw-deep-' + [guid]::NewGuid())
python -B round3/prepare.py --project ../../.. --out $archive
$inputNpz = Join-Path $archive 'cuomo.npz'
python -B round1/run.py --out round1/replay
python -B round3/run.py --archive $inputNpz --out round3/replay
python -B round5/run.py --archive $inputNpz --encoder round3/replay --out round5/replay
python -B round5/run.py --archive $inputNpz --encoder round3/replay --out round5/replay_corrupt --change-test
python -B round5/run.py --archive $inputNpz --encoder round3/replay --out round5/replay_bottleneck --predictive-bottleneck
```

[第 1 轮](round1/REPORT.md) · [第 2 轮](round2/REPORT.md) · [第 3 轮](round3/REPORT.md) · [第 4 轮](round4/REPORT.md) · [第 5 轮](round5/REPORT.md) · [scGen 复现](round4/SCGEN_ADDENDUM.md) · [核验回执](VERIFY.txt)
