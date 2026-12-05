# R3 复现入口

从本目录运行以下命令。训练和评分输出应使用新的目录。各回执中的环境、划分和原始文件哈希用于复核。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Path replay -Force | Out-Null
python -B LatentCellWorld_src_R3/validate.py
python -B LatentCellWorld_research_R3/validate.py
python -B LatentCellWorld_research_R3/run.py synthetic --out replay/synthetic
python -B LatentCellWorld_research_R3/run.py distribution-demo --out replay/distribution.json
python -B LatentCellWorld_research_R3/run.py archive --archive LatentCellWorld_research_R3/research/results/archive_input/smoke.npz --manifest LatentCellWorld_research_R3/research/results/archive_input/smoke.json --out replay/archived-smoke
python -B LatentCellWorld_research_R3/run.py audit --csv LatentCellWorld_research_R3/research/evidence/R2_BASELINE_COMPARISON.csv --report LatentCellWorld_research_R3/research/evidence/R2_USER_REPORT.md --output replay/R2_recalculation.json

python -B candidate/LatentCellWorld_src_R3/validate.py
python -B candidate/LatentCellWorld_research_R3/validate.py
python -B candidate/LatentCellWorld_research_R3/run.py synthetic --out replay/candidate-synthetic
python -B diagnostics/rank_recheck.py
python -B diagnostics/exact_null_study.py
python -B candidate/LatentCellWorld_research_R3/run.py archive --archive observational/evidence/observed_summary.npz --manifest observational/evidence/observed_summary.json --out replay/candidate-observation
```

原始研究测试在本次 Windows 环境复现了一个浮点容差断言失败。后续命令可单独执行。精确零响应脚本汇报到其同目录 JSON，两次运行逐字节一致。Cuomo 从本地表达 ZIP 完整重跑的命令和数据合同另见 [观察基准](observational/README.md)。[完整报告](REPORT.md)
