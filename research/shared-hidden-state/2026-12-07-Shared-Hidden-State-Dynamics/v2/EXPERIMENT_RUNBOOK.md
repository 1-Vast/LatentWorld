# LW-STATE-004 复跑

在本目录用 Python 复跑验证包与合成对照。

```powershell
python -B verify_bundle.py --bundle LatentWorld_Research_Verification_2026-12-07.zip --out evidence/bundle_replay.json
python -B synthetic_controls.py --out evidence/synthetic_controls.json
```

AutoDL 的现有执行目录为 `/root/autodl-tmp/lw_state_004`。真实数据诊断使用冻结脚本、预测缓存与本轮读出代码。

```bash
cd /root/autodl-tmp/lw_state_004
export CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
P=/root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python
"$P" -B independent_reader.py --prior /root/autodl-tmp/lw_protocol_20261207 \
  --state /root/autodl-tmp/lw_state_002 --out replay
```

真实读出结果为 `reader.json` 和 `reader_edges.csv`。三个结果口径是本轮新跑的数学复核、合成对照与冻结自然队列的 CPU 诊断。当前记录位于 [实验报告](EXPERIMENT_REPORT.md)。
