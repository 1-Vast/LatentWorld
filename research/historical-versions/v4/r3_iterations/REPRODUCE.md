# 五轮复现与文件核验

运行环境为 Windows PowerShell、Python 3.14.4、NumPy 2.4.4、SciPy 1.17.1、scikit-learn 1.8.0 和 PyTorch 2.12.0+cpu。项目和现有数据留在原路径。轮次 1、2 直接引用冻结的 R3 观察档案，轮次 4 复用 R3 的平衡 Sinkhorn。原始输入的定位与哈希由轮次脚本和回执记录。

从 `D:\cell\projects\LatentCellWorld\research\v4\r3_iterations` 运行。各步的非零退出码表示恢复或环境修复后需重跑该步。

```powershell
$project = (Resolve-Path ../../..).Path
$replay = Join-Path $env:TEMP ('lcw-r3-replay-' + [guid]::NewGuid())
New-Item -ItemType Directory $replay | Out-Null
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = (Resolve-Path ../r3_followup/LatentCellWorld_research_R3/research).Path
python -B round1/run.py --project $project --out "$replay/round1"
python -B round2/run.py --out "$replay/r2.json"
python -B round2/check_bridge.py --out "$replay/bridge.json"
Copy-Item round3,round4,round5 -Destination $replay -Recurse
foreach ($round in 3..5) {
    python -B "$replay/round$round/run.py"
    if ($LASTEXITCODE) { throw "Round $round failed" }
}
```

| 证据 | 核验结果 |
|---|---|
| `round1/evidence` | 5,760 条评分在单线程重跑逐字节一致。结果 JSON 解析后整个对象一致。未限制 BLAS 线程的重跑，评分键一致，最大误差差值为 1.56e−9。替换留出目标的代码检查再次通过。 |
| `round2` | 结果及构造补查的两个 JSON 逐字节一致。以训练设计谱和低秩反例为逐设计证据。 |
| `round3` | 2,304 条评分、12 条选参和汇总逐字节一致。 |
| `round4` | 480 条预测、576 条 OT 记录和汇总逐字节一致。临时目录首次重放缺少 R3 transport 导入路径，设置 `PYTHONPATH` 后成功。 |
| `round5` | 384 条评分和汇总逐字节一致。 |
| 仓库核心基线 | 与 `research/phase4_r2/manifests/core_before.sha256` 比较，42 项全部匹配。 |

复现产物与原始产物按相对路径比对。研究目录用以下命令核验完整性。

```powershell
Get-Content SHA256SUMS | ForEach-Object {
    $digest, $path = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $digest) {
        throw "Checksum mismatch: $path"
    }
}
```

[总报告](REPORT.md) · [数学复核](MATH_REVIEW.md) · [校验清单](SHA256SUMS)
