# 服务器复算

授权服务器研究目录为 `/root/autodl-tmp/lcw_wot_postcut_generator_20261211`。大规模输入、完整预测、保存中态及训练参数均在服务器。输出新建独立目录，不更新既有实验。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
ORIG="$D/lcw_wot_query_order_20261211"
EXT="$D/lcw_drug_memory_external.vcpq4Ifp"
BASE="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$BASE:$ORIG:$EXT:$D/lcw_functional_branch30_20261203/deps"
cd "$D/lcw_wot_postcut_generator_20261211"
OUT="reproduce_$(date +%s)"
mkdir "$OUT"
"$P" -B offgrid.py "$D/datatset/Waddington-OT" "$OUT/extra"
diff -qr extra "$OUT/extra"
"$P" -B run.py "$ORIG/input" "$OUT/extra" "$ORIG/run" "$OUT/main"
diff -qr main "$OUT/main"
"$P" -B switch.py "$EXT" "$OUT/switch"
diff -qr switch_primary "$OUT/switch"
"$P" -B feedback.py "$ORIG/input" "$OUT/main" "$OUT/feedback"
diff -qr feedback "$OUT/feedback"
"$P" -B verify.py "$OUT/main" > "$OUT/verification.json"
cmp verification.json "$OUT/verification.json"
"$P" -B correct_prior.py "$ORIG/run" > "$OUT/prior_cut_change_correction.json"
cmp prior_cut_change_correction.json "$OUT/prior_cut_change_correction.json"
sha256sum -c --quiet archive.sha256
sha256sum -c --quiet feedback.sha256
~~~

原始 TAR 重提、拟合、实际日程比较、状态反馈、独立积分及上轮指标重算均已从干净输出目录复核。逐文件比较与两份哈希清单均通过。

[RNA 分支评分](scores.json) · [肉瘤及乳腺癌细胞功能计数评分](switch_scores.json) · [服务器文件校验](archive.sha256) · [反馈文件校验](feedback.sha256)
