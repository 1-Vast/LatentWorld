# 授权服务器复算

远程目录为 `/root/autodl-tmp/lcw_sibling_probe_state_20261211`。完整模型、短时观测、预测和原始工作簿留在服务器。新运行写入独立目录，复用源数据哈希。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
ECO="$D/lcw_temporal_lineage.TiIUlxdk/drug/ecology"
SRC="$D/lcw_follow50_20261203/external"
W="$SRC/raw/tnbc-27418406.xlsx"
L="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
export PYTHONPATH="$ECO:$ECO/deps:$D/lcw_drug_action_alignment_20261211:$D/lcw_held_recovery_generator_20261211:$SRC:$L"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$D/lcw_sibling_probe_state_20261211"
OUT="reproduce_$(date +%s)"
mkdir "$OUT"
"$P" -B mda.py "$W" "$OUT/mda"
"$P" -B compare_runs.py mda_primary "$OUT/mda"
"$P" -B emond.py "$ECO" "$OUT/emond"
"$P" -B compare_runs.py emond_primary "$OUT/emond"
"$P" -B probe_bound.py "$W" "$OUT/observability.json"
cmp observability.json "$OUT/observability.json"
"$P" -B verify.py "$W" "$OUT/mda" "$ECO" "$OUT/observability.json" "$OUT/scratch" > "$OUT/verification.json"
sha256sum -c --quiet archive.sha256
~~~

已在干净输出目录完成上述复跑。比较脚本对模型数组和评分使用 \(5\times10^{-8}\) 的绝对误差阈值，并对所有可评分的动作判断要求完全一致。独立积分、线性规划对偶、保护标签测试及归档哈希均通过。 [MDA 复跑数值](mda_repro.json) · [Émond 复跑数值](emond_repro.json) · [输入与归档哈希](archive.sha256)
