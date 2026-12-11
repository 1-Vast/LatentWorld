# 授权服务器复算

原有模型、输入面板及分折文件仍在原目录。此轮的逐行条件预测、直接表参数和重复运行在
`/root/autodl-tmp/lcw_landscape_research_integration_20261211`。本地保留代码、汇总和文件指纹。原先模型、图、真值与状态定义沿用 [先前服务器复算记录](../2026-12-11-landscape-first-entry/RUN.md)。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
OLD="$D/lcw_landscape_first_entry_20261211"
PANEL="$D/lcw_branch_predictive_flow_20261211/ekar_source/panel"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$OLD:$D/lcw_within_stage_ekar_20261211:$D/lcw_pseudotime_shared_flow_20261211:$D/lcw_end_to_end_pretraining_20261211:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps"
(cd "$OLD" && sha256sum -c --quiet runs/archive.sha256)
cd "$D/lcw_landscape_research_integration_20261211"
OUT="reproduce_$(date +%s)"
"$P" -B landmark.py "$OLD/runs" "$PANEL" "$OUT"
diff -qr scored "$OUT"
sha256sum -c --quiet archive.sha256
~~~

两次服务器完整运行得到逐字节一致的逐行预测、每折直接表和评分。三种阈值、两个剂量、三个日期共 18 个评价单元。条件概率由矩阵递推和既有预测 CDF 比值两种算法复核。比较全部三种阈值时，最大绝对差为 \(3.372302437298913\times10^{-15}\)。

[评分](scores.json) · [文件指纹](archive.sha256)
