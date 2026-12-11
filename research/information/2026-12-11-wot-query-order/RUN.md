# 授权服务器复算

研究目录为 `/root/autodl-tmp/lcw_wot_query_order_20261211`。共享集、逐文库表达、权重及完整预测在服务器。本地保留代码和紧凑证据。原始数据位于 `/root/autodl-tmp/datatset/Waddington-OT`。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
cd "$D/lcw_wot_query_order_20261211"
OUT="reproduce_$(date +%s)"
mkdir "$OUT"
"$P" -B prepare.py "$D/datatset/Waddington-OT" "$OUT/input"
diff -qr input "$OUT/input"
"$P" -B fit.py "$OUT/input" "$OUT/run"
diff -qr run "$OUT/run"
"$P" -B null_order.py "$OUT/run" "$OUT/null"
diff -qr null "$OUT/null"
"$P" -B bound.py "$OUT/run" > "$OUT/bounds.json"
cmp bounds.json "$OUT/bounds.json"
"$P" -B verify.py "$OUT/input" "$OUT/run" "$OUT/check"
cmp check/verification.json "$OUT/check/verification.json"
sha256sum -c --quiet archive.sha256
sha256sum -c --quiet null.sha256
~~~

已从原始 TAR 重提 39 份文库。重提样本、两次整运行拟合、63 次乱序汇总、后验界限及独立验证与原归档一致，两份 SHA-256 清单均通过。

[归档哈希](archive.sha256) · [乱序哈希](null.sha256)
