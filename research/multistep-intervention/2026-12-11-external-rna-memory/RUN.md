# 在授权服务器复算

本轮完整归档为 `/root/autodl-tmp/lcw_external_rna_memory_20261211`。实验均使用该服务器 CPU 上的 NumPy、SciPy、pandas；三维解析转移无需 GPU。本地保留代码、逐号摘要和样本登记。逐基因实测与预测、权重、读出基底和每折切点均在远程。以下命令可在新的远程目录运行，将本包的 Python 文件复制到该目录，并准备相同原始输入。

```bash
D=/root/autodl-tmp
REF="$D/lcw_external_rna_memory_20261211"
STRICT="$D/lcw_clonal_rna_branch_flow_20261211/strict"
SRC="$STRICT/seen"
TARGET="$D/lcw_server_rollout_20261201/dynamics/gse306207_panel.npz"
HGNC="$D/lcw_temporal_lineage.TiIUlxdk/decision-time/pdac-sc/program-validation/hgnc.tsv"
PY=/root/miniconda3/bin/python
export PYTHONPATH="$D/lcw_state_reuse_20261202/pulses:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p source
"$PY" -B prepare_weekly.py --counts "$REF/source/weekly_counts.txt.gz" --matrix "$REF/source/weekly_series.txt.gz" --out source/weekly.npz
P=source/weekly.npz
"$PY" -B weekly_flow.py --source "$SRC" --panel "$P" --out weekly
"$PY" -B weekly_truth.py --counts "$REF/source/weekly_counts.txt.gz" --matrix "$REF/source/weekly_series.txt.gz" --strict "$STRICT" --out truth
"$PY" -B verify_weekly.py --panel "$P" --source "$SRC" --weekly weekly --out weekly_verification.json
"$PY" -B paired_update.py --source "$SRC" --panel "$P" --out paired
"$PY" -B secant_flow.py --panel "$P" --source "$SRC" --out secant64
"$PY" -B secant_flow.py --panel "$P" --broad --out secant_broad
"$PY" -B verify_secant.py --panel "$P" --source "$SRC" --run secant64 --out secant64_verification.json
"$PY" -B verify_secant.py --panel "$P" --broad --run secant_broad --out secant_broad_verification.json
"$PY" -B fir_direct.py --panel "$P" --source "$SRC" --out fir
"$PY" -B secant_update.py --panel "$P" --source "$SRC" --out secant_update
"$PY" -B verify_extra.py --panel "$P" --fir fir --update secant_update --out verification_extra.json
"$PY" -B readout_ceiling.py --narrow secant64 --broad secant_broad --out readout_ceiling.json
"$PY" -B same_capacity.py --secant64 secant64 --secant-broad secant_broad --panel "$P" --out same_capacity
"$PY" -B transfer.py --strict "$STRICT" --a375 "$TARGET" --gene-map "$HGNC" --out a375
"$PY" -B verify_transfer.py --strict "$STRICT" --a375 "$TARGET" --gene-map "$HGNC" --run a375
"$PY" -B readout_87326.py --xlsx "$REF/source/withdrawal.xlsx" --strict "$STRICT" --out withdrawal
"$PY" -B verify_withdrawal.py --xlsx "$REF/source/withdrawal.xlsx" --strict "$STRICT" --run withdrawal
```

[WM239A 原始计数及 SHA256](weekly_source.json) · [GSE87326 输入来源与校验值](withdrawal_scores.json) · [A375 输入、映射与源权重校验值](a375_scores.json) · [远程产物字节与 SHA256](remote_manifest.json)

远程 `weekly/`、`secant64/`、`secant_broad/`、`same_capacity/` 各折保留所用的 RNA 基因、训练行、共享态、动作场和直接预测。每个来源折反复使用同一份 WM239A 文库。逐基因读出在文件内，基因数不参加独立重复计数。`paired/` 和 `secant_update/` 分别保存第 2 周、第 3 周的双留编号观测交换，独立复核器按相同预算比较。`truth/` 为从原始计数重建的真实差、严格按编号的比较和尺度敏感性。`fir/` 为直接滞后响应。`a375/`、`withdrawal/` 为独立研究的单列结果。

[前两周拟合核验](weekly_verification.json) · [64 基因连续场核验](secant64_verification.json) · [宽面板连续场核验](secant_broad_verification.json) · [标记、预测增量交换与 FIR 复算](verification_extra.json)

