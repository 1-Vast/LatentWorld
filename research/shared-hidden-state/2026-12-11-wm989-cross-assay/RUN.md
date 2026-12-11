# 授权服务器复跑

服务器目录为 /root/autodl-tmp/lcw_wm989_cross_assay_20261211。以下命令从该目录执行。results/primary 保存首轮，results/sensitivity 为新增固定基准及匹配错换的主报告版本，results/replay 是逐字节独立复验的输出。全部冻结参数及逐克隆预测保存在各结果的 frozen、folds 子目录。

~~~sh
D=/root/autodl-tmp
PY=/root/miniconda3/bin/python
W="$D/lcw_clonal_rna_branch_flow_20261211"
B="$D/lcw_rna_barcode_state_20261211"
H="$D/lcw_v5_report10_20261203/history"
DNA="$D/lcw_barcode_flow.EWRZ8MK4"
export PYTHONPATH="$W:$B:$D/latentcellworld_phase4_r2_20261130/resources/embedding_deps:$D/lcw_functional_branch30_20261203/deps:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B cross_assay.py --groups "$H/wm989_groups.tsv" --counts "$H/wm989_counts.npz" \
  --genes "$D/lcw_multistream_20261203/reuse/data/wm989_genes.txt" --routes "$H/wm989_routes.json" \
  --run "$W/run" --strict "$W/strict" --cut "$B/cut" --pooled "$DNA/counts-pooled.npz" \
  --primary "$DNA/counts-primary.npz" --out results/sensitivity
"$PY" -B verify.py results/sensitivity
"$PY" -B novel.py results/sensitivity "$W/run/units.npz"
~~~
