# 授权服务器复算

服务器目录为 `/root/autodl-tmp/lcw_policy_calibrated_state_20261211`。训练和预测结果位于该处。本地保留协议、评分、代码和指纹。

~~~bash
set -eu
D=/root/autodl-tmp
P=/root/miniconda3/bin/python
Q="$D/lcw_query_shift_state_20261211"
L="$D/latentcellworld_validation_20261130/legacy_diagnostic/diagnostic_venv/lib/python3.10/site-packages"
C="$D/lcw_branch_native_functional_20261204a/CHLA9-input.npz"
M="$D/lcw_fivephase_scigeneralization_20261204a/results/combo.npz"
A="$D/lcw_branch_predictive_flow_20261211/populations.npz"
R="$D/lcw_held_recovery_generator_20261211"
E="$D/lcw_follow50_20261203/external"
cd "$D/lcw_policy_calibrated_state_20261211"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT="runs/reproduce_$(date +%s)"
mkdir "$OUT"
PYTHONPATH="$Q:$L" "$P" -B policy.py "$Q/inputs/CHLA9.npz" "$Q/runs/primary/CHLA9/predictions.npz" "$OUT/main"
PYTHONPATH="$R:$E:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/latentcellworld_validation_20261130/mirror/venv/lib/python3.10/site-packages" "$P" -B ctg.py "$E/raw/tnbc-27418406.xlsx" "$R/mixture_results" "$OUT/ctg"
PYTHONPATH="$L" "$P" -B submenu.py "$C" "$M" "$OUT/submenus"
PYTHONPATH="$L" "$P" -B allocate.py "$C" "$M" "$OUT/allocation"
for name in main ctg submenus allocation; do
  diff -qr "runs/$name" "$OUT/$name"
done
PYTHONPATH="$Q:$L" "$P" -B verify.py "$OUT" "$Q/inputs/CHLA9.npz" "$C" "$A" > "$OUT/verification.json"
cmp runs/verification.json "$OUT/verification.json"
sha256sum -c --quiet runs/archive.sha256
~~~

[嵌套二药策略](scores.json) · [MDA-MB-231 孔评分](ctg_scores.json) · [子菜单评分](submenu_scores.json) · [匹配指派](allocation_scores.json) · [指纹](archive.sha256)
