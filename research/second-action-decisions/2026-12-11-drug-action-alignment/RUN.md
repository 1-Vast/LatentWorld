# 授权服务器复算

工作目录为 `/root/autodl-tmp/lcw_drug_action_alignment_20261211`。原始技术孔表、拟合、每折参数及所有预测保存在服务器。本地归档脚本、证书及紧凑评分。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
SRC="$D/lcw_follow50_20261203/external"
W="$SRC/raw/tnbc-27418406.xlsx"
export PYTHONPATH="$D/lcw_held_recovery_generator_20261211:$SRC:$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$D/lcw_drug_action_alignment_20261211"
OUT="reproduce_$(date +%s)"
mkdir "$OUT"
"$P" -B rank_audit.py "$W" "$OUT/rank.json"
cmp rank.json "$OUT/rank.json"
"$P" -B alignment.py "$W" "$OUT/raw"
diff -qr main "$OUT/raw"
"$P" -B alignment.py "$W" "$OUT/vehicle" --scale vehicle
diff -qr vehicle "$OUT/vehicle"
"$P" -B sensitive_anchor.py "$W" "$OUT/raw" "$OUT/vehicle" "$OUT/sensitive"
diff -qr sensitive "$OUT/sensitive"
"$P" -B verify.py "$W" "$OUT/rank.json" "$OUT/raw" "$OUT/vehicle" > "$OUT/verification.json"
cmp verification.json "$OUT/verification.json"
sha256sum -c --quiet archive.sha256
sha256sum -c --quiet sensitive.sha256
~~~

从原始工作簿重跑了秩证书、两种尺度的整首段留出、敏感锚点和独立验证。逐文件比较、两份哈希清单及两组三阶角点的独立核验均通过。

[主实验哈希](archive.sha256) · [敏感锚点哈希](sensitive.sha256)
